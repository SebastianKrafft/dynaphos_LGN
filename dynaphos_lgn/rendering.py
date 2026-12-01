"""Turning recruited tissue into a rendered percept.

Two renderers, chosen per electrode:

`EllipseGaussianRenderer`
    One elliptical Gaussian per electrode, shaped by the local
    magnification at its center.
`ScatterRenderer`
    Every recruited voxel splatted at its own atlas position, weighted
    by its recruitment.

Both return activation maps with a peak of 1; brightness is applied by
the simulator.
"""
import math
from typing import Mapping, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F



def visual_field_grid(params: Mapping, device=None, dtype=None
                      ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pixel-center coordinates of the rendered image, in degrees.

    Row 0 is the lower visual field (y increases with the row), so show
    images with ``origin='lower'`` or flip camera frames.
    """
    res_x, res_y = params['run']['resolution']
    x_org, y_org = params['run']['origin']
    half = params['run']['view_angle'] / 2
    x = torch.linspace(x_org - half, x_org + half, res_x,
                       device=device, dtype=dtype)
    y = torch.linspace(y_org - half, y_org + half, res_y,
                       device=device, dtype=dtype)
    return torch.meshgrid(x, y, indexing='xy')


class EllipseGaussianRenderer:
    """Anisotropic Gaussian phosphenes, one per electrode.

    :param centers_xy: (n, 2) phosphene centers in visual-field degrees.
    :param orientation_rad: (n,) major-axis direction, radians.
    :param params: Dynaphos-style parameter dict (needs `run`).
    :param data_kwargs: ``dict(device=..., dtype=...)``.
    """

    def __init__(self, centers_xy: np.ndarray, orientation_rad: np.ndarray,
                 params: Mapping, data_kwargs: Optional[dict] = None):
        data_kwargs = data_kwargs or {}
        grid_x, grid_y = visual_field_grid(params, **data_kwargs)
        centers = torch.as_tensor(np.asarray(centers_xy), **data_kwargs)
        theta = torch.as_tensor(np.asarray(orientation_rad), **data_kwargs)
        theta = torch.nan_to_num(theta, nan=0.0)

        dx = grid_x[None] - centers[:, 0, None, None]
        dy = grid_y[None] - centers[:, 1, None, None]
        cos = torch.cos(theta)[:, None, None]
        sin = torch.sin(theta)[:, None, None]

        # Fixed at setup: only the sigmas move at runtime. Squared
        # distances along the major and minor axes.
        self.u2 = (dx * cos + dy * sin) ** 2
        self.v2 = (-dx * sin + dy * cos) ** 2
        self.n_phosphenes = len(centers)
        self.resolution = (self.u2.shape[-2], self.u2.shape[-1])
        # Floor on sigma: small enough to be invisible, large enough
        # that 1 / sigma^3 stays finite.
        self._eps = torch.finfo(self.u2.dtype).eps

    def render(self, sigma_major: torch.Tensor,
               sigma_minor: torch.Tensor) -> torch.Tensor:
        """Activation maps, peak 1.

        :param sigma_major: (..., n, 1, 1) major-axis sigma, degrees.
        :param sigma_minor: (..., n, 1, 1) minor-axis sigma, degrees.
        """
        # Per-electrode factors first, so the full maps see one
        # multiply-add and the exp.
        a = -0.5 / torch.clamp(sigma_major, min=self._eps) ** 2
        b = -0.5 / torch.clamp(sigma_minor, min=self._eps) ** 2
        return torch.exp(torch.addcmul(a * self.u2, b, self.v2))


def _gaussian_kernel1d(sigma_px: torch.Tensor, radius: int,
                       truncation_sigmas: float) -> torch.Tensor:
    """(n, 2*radius+1) normalized 1-D Gaussian kernels, differentiable
    in `sigma_px`.

    Each kernel is tapered to reach zero at its own `truncation_sigmas`
    (or one tap past `radius`, if that is nearer) instead of stepping
    down to it, so a separable blur leaves no hard-edged square around a
    splatted point -- and a kernel does not depend on how wide the others
    sharing the array are.
    """
    offsets = torch.arange(-radius, radius + 1, device=sigma_px.device,
                           dtype=sigma_px.dtype)
    s = torch.clamp(sigma_px, min=1e-3)[:, None]
    cut = torch.clamp(truncation_sigmas * s, max=radius + 1)
    k = torch.exp(-0.5 * (offsets[None, :] / s) ** 2)
    k = torch.clamp(k - torch.exp(-0.5 * (cut / s) ** 2), min=0.0)
    return k / k.sum(dim=1, keepdim=True)


def gaussian_blur(images: torch.Tensor, sigma_px: torch.Tensor,
                  truncation_sigmas: float, max_radius_px: int
                  ) -> torch.Tensor:
    """Separable Gaussian blur, one bandwidth per image.

    :param images: (n, H, W).
    :param sigma_px: (n,) bandwidth, pixels.
    :param truncation_sigmas: Kernel half-width, in sigmas of the widest
        bandwidth.
    :param max_radius_px: Kernel half-width budget. Past it the tapered
        kernel still falls to zero, just over fewer sigmas.
    """
    n, h, w = images.shape
    # Sized from the live bandwidth so a narrow blur stays cheap.
    radius = int(min(max_radius_px,
                     max(1, math.ceil(truncation_sigmas
                                      * float(sigma_px.detach().max())))))
    kernel = _gaussian_kernel1d(sigma_px, radius, truncation_sigmas)
    kx = kernel.reshape(n, 1, 1, -1)
    ky = kernel.reshape(n, 1, -1, 1)
    images = images.reshape(1, n, h, w)
    images = F.conv2d(F.pad(images, (radius, radius, 0, 0),
                            mode='constant'), kx, groups=n)
    images = F.conv2d(F.pad(images, (0, 0, radius, radius),
                            mode='constant'), ky, groups=n)
    return images.reshape(n, h, w)


class ScatterRenderer:
    """Per-voxel scatter rendering with a small splat kernel.

    Point positions are fixed, so their bilinear splat weights are
    precomputed; the forward pass is a scatter-add into a per-electrode
    patch followed by a separable Gaussian blur. The patch is padded by
    the widest kernel the bandwidth ceiling allows, so a splat is never
    cropped by its own patch.

    :param points_xy: (n_electrodes, n_points, 2) point positions, deg.
    :param centers_xy: (n_electrodes, 2) patch centers, deg.
    :param params: Dynaphos-style parameter dict.
    :param patch_radius_deg: (n_electrodes,) half-width of each patch.
    :param bandwidth_floor_deg: (n_electrodes,) lower clamp on the splat
        kernel, from the point cloud's own spacing.
    :param bandwidth_ceiling_deg: (n_electrodes,) upper clamp.
    :param extra_blur_deg: Largest blur added on top of the clamped
        bandwidth, e.g. a receptive field; widens the kernel cap.
    """

    def __init__(self, points_xy: np.ndarray, centers_xy: np.ndarray,
                 params: Mapping, patch_radius_deg: np.ndarray,
                 bandwidth_floor_deg: np.ndarray,
                 bandwidth_ceiling_deg: np.ndarray,
                 data_kwargs: Optional[dict] = None,
                 extra_blur_deg: float = 0.0):
        data_kwargs = data_kwargs or {}
        self.params = params
        device = data_kwargs.get('device', None)
        dtype = data_kwargs.get('dtype', torch.float32)

        res_x, res_y = params['run']['resolution']
        x_org, y_org = params['run']['origin']
        half = params['run']['view_angle'] / 2
        self.resolution = (res_y, res_x)
        self.deg_per_px_x = (2 * half) / max(res_x - 1, 1)
        self.deg_per_px_y = (2 * half) / max(res_y - 1, 1)
        self.x_min, self.y_min = x_org - half, y_org - half

        points = np.asarray(points_xy, dtype=float)
        centers = np.asarray(centers_xy, dtype=float)
        self.n_electrodes, self.n_points, _ = points.shape

        # -- bandwidth clamps ---------------------------------------
        px_deg = min(self.deg_per_px_x, self.deg_per_px_y)
        floor_px = params['rendering']['scatter_bandwidth_floor_pixels']
        floor = np.maximum(np.nan_to_num(bandwidth_floor_deg),
                           floor_px * px_deg)
        ceiling = np.maximum(np.nan_to_num(bandwidth_ceiling_deg),
                             floor * 1.001)
        self.bandwidth_floor = torch.as_tensor(floor, device=device,
                                               dtype=dtype)
        self.bandwidth_ceiling = torch.as_tensor(ceiling, device=device,
                                                 dtype=dtype)
        self._smooth_clamp_softness = params['rendering'][
            'smooth_clamp_softness_fraction']

        # -- blur kernel budget (fixed) ------------------------------
        # `bandwidth_deg` never exceeds the ceiling (a smooth min stays
        # below its bound), and the extra blur widens it in quadrature,
        # so this is the widest kernel `render` needs.
        self.kernel_truncation_sigmas = params['rendering'][
            'scatter_kernel_truncation_sigmas']
        widest = math.hypot(float(np.max(ceiling)), extra_blur_deg)
        self.max_kernel_radius_px = max(1, math.ceil(
            self.kernel_truncation_sigmas * widest / px_deg))

        # -- patch geometry (fixed) ---------------------------------
        # Points are kept within `point_radius_px` of the center; the
        # patch adds the bilinear splat's extra pixel and the kernel
        # budget around that, so whatever is kept is blurred in full.
        radius_px_x = np.ceil(np.asarray(patch_radius_deg)
                              / self.deg_per_px_x).astype(int)
        radius_px_y = np.ceil(np.asarray(patch_radius_deg)
                              / self.deg_per_px_y).astype(int)
        self.point_radius_px = int(max(1, min(int(np.nanmax(
            np.maximum(radius_px_x, radius_px_y))), max(res_x, res_y))))
        self.patch_margin_px = self.max_kernel_radius_px
        self.patch_radius_px = (self.point_radius_px + 1
                                + self.patch_margin_px)
        self.patch_size = 2 * self.patch_radius_px + 1

        cx = np.round((centers[:, 0] - self.x_min) / self.deg_per_px_x)
        cy = np.round((centers[:, 1] - self.y_min) / self.deg_per_px_y)
        self.origin_px = np.stack([cx - self.patch_radius_px,
                                   cy - self.patch_radius_px], axis=1)

        # -- bilinear splat weights (fixed) --------------------------
        px = (points[..., 0] - self.x_min) / self.deg_per_px_x
        py = (points[..., 1] - self.y_min) / self.deg_per_px_y
        lx = px - self.origin_px[:, 0:1]
        ly = py - self.origin_px[:, 1:2]

        x0 = np.floor(lx).astype(int)
        y0 = np.floor(ly).astype(int)
        fx = lx - x0
        fy = ly - y0

        idx_list, w_list = [], []
        for dy in (0, 1):
            for dx in (0, 1):
                xi, yi = x0 + dx, y0 + dy
                # Only the core, not the margin: a point splatted into
                # the margin would have its kernel cut by the patch edge.
                lo = self.patch_margin_px
                hi = self.patch_size - self.patch_margin_px
                inside = ((xi >= lo) & (xi < hi)
                          & (yi >= lo) & (yi < hi))
                w = ((fx if dx else 1 - fx) * (fy if dy else 1 - fy))
                idx_list.append(np.where(inside,
                                         yi * self.patch_size + xi, 0))
                w_list.append(np.where(inside, w, 0.0))

        self.splat_index = torch.as_tensor(
            np.stack(idx_list, axis=-1).reshape(self.n_electrodes, -1),
            device=device, dtype=torch.long)
        self.splat_weight = torch.as_tensor(
            np.stack(w_list, axis=-1).reshape(self.n_electrodes, -1),
            device=device, dtype=dtype)

        # -- patch -> image placement (fixed) ------------------------
        # Placing a patch is a shift and a crop, done as two products
        # with 0/1 matrices: exact (without TF32), deterministic, and
        # fast on CUDA, where a deterministic scatter-add is not.
        ay = np.arange(self.patch_size)
        rows = (np.arange(res_y)[None, :, None]
                - self.origin_px[:, 1, None, None]) == ay[None, None, :]
        cols = (np.arange(res_x)[None, None, :]
                - self.origin_px[:, 0, None, None]) == ay[None, :, None]
        self.place_rows = torch.as_tensor(rows, device=device, dtype=dtype)
        self.place_cols = torch.as_tensor(cols, device=device, dtype=dtype)
        self._dtype, self._device = dtype, device

    def bandwidth_deg(self, weights: torch.Tensor,
                      points_xy: torch.Tensor,
                      adaptive: bool = True) -> torch.Tensor:
        """Splat bandwidth per electrode, degrees.

        The precomputed floor, or with ``adaptive=True`` a Scott-style
        ``h = s * n_eff ** (-1/6)`` from the live weights (weighted
        spread `s`, Kish effective sample size `n_eff`), smoothly clamped
        between floor and ceiling.
        """
        floor = self.bandwidth_floor
        if not adaptive:
            return floor

        w = torch.clamp(weights, min=0)
        total = w.sum(dim=-1, keepdim=True) + 1e-12
        centroid = (w.unsqueeze(-1) * points_xy).sum(dim=-2,
                                                     keepdim=True) / \
            total.unsqueeze(-1)
        delta = points_xy - centroid
        var = (w.unsqueeze(-1) * delta ** 2).sum(dim=-2) / total
        spread = torch.sqrt(var.sum(dim=-1) + 1e-12)
        n_eff = total.squeeze(-1) ** 2 / ((w ** 2).sum(dim=-1) + 1e-12)
        h = spread * torch.clamp(n_eff, min=1.0) ** (-1.0 / 6.0)
        return _smooth_clamp(h, floor, self.bandwidth_ceiling,
                             self._smooth_clamp_softness)

    def render(self, weights: torch.Tensor,
               bandwidth_deg: torch.Tensor) -> torch.Tensor:
        """Rendered activation maps, peak 1.

        :param weights: (..., n_electrodes, n_points) recruitment weights.
        :param bandwidth_deg: (..., n_electrodes) splat bandwidth, or
            (n_electrodes,) shared across the leading dimensions.
        :return: (..., n_electrodes, res_y, res_x)
        """
        n = self.n_electrodes
        lead = weights.shape[:-2]
        w = torch.clamp(weights, min=0).reshape(-1, n, self.n_points)
        batch = w.shape[0]
        # Each point contributes to the four pixels it falls between,
        # and `splat_weight` is point-major (p occupies slots 4p..4p+3),
        # so repeating each weight four times lines the two up.
        contrib = w.repeat_interleave(4, dim=-1) * self.splat_weight

        patch = torch.zeros(batch, n, self.patch_size * self.patch_size,
                            device=w.device, dtype=w.dtype)
        patch = patch.scatter_add(
            2, self.splat_index.expand(batch, -1, -1), contrib)
        # Every (row, electrode) pair is its own image, blurred with its
        # own kernel.
        patch = patch.reshape(batch * n, self.patch_size, self.patch_size)

        sigma_px = (bandwidth_deg.expand(*lead, n).reshape(-1)
                    / min(self.deg_per_px_x, self.deg_per_px_y))
        patch = gaussian_blur(patch, sigma_px, self.kernel_truncation_sigmas,
                              self.max_kernel_radius_px)

        patch = patch.reshape(batch, n, self.patch_size, self.patch_size)
        peak = patch.amax(dim=(-2, -1), keepdim=True)
        patch = patch / (peak + 1e-12)

        image = self.place_rows @ patch @ self.place_cols
        return image.reshape(*lead, n, *self.resolution)


def _smooth_max(a: torch.Tensor, b: torch.Tensor,
                softness: torch.Tensor) -> torch.Tensor:
    return 0.5 * (a + b + torch.sqrt((a - b) ** 2 + softness ** 2))


def _smooth_min(a: torch.Tensor, b: torch.Tensor,
                softness: torch.Tensor) -> torch.Tensor:
    return 0.5 * (a + b - torch.sqrt((a - b) ** 2 + softness ** 2))


def _smooth_clamp(x: torch.Tensor, low: torch.Tensor,
                  high: torch.Tensor, softness_fraction: float = 0.05
                  ) -> torch.Tensor:
    """Differentiable ``clamp(x, low, high)`` that still passes a small
    gradient through saturated values."""
    span = torch.clamp(high - low, min=1e-9)
    softness = softness_fraction * span
    return _smooth_min(_smooth_max(x, low, softness), high, softness)
