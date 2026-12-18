"""Cross-check the fused FFT against two explicit Fresnel integrals on a small grid."""
import math
import cmath
import torch

from source import Config, OpticalMul
from source.propagator import DoublePlane, PropagatorSphericalLens, SphericalImager


def test_single_lens():
    cfg = Config.compact()
    n = 48
    wavelength = cfg.wavelength
    plane = DoublePlane(n, aperture=1.2e-3)
    x = plane.linspace_by_x
    field = torch.exp(-((x[:, None]-1e-4)**2 + (x[None, :]+2e-4)**2)/1e-8).to(torch.complex128)

    def propagate(u, src, dst, z):
        kernel = torch.exp(1j*math.pi*(dst[:, None]-src)**2/(wavelength*z))
        gain = cmath.exp(2j*math.pi*z/wavelength)/(1j*wavelength*z)
        return (kernel @ u @ kernel.T) * gain * (src[1]-src[0])**2

    for (a, b), focal in zip(cfg.conjugates, (cfg.focal_1, cfg.focal_2)):
        # Match the spectral sampling of the padded imager on the lens plane.
        p = torch.arange(-48, 49, dtype=torch.float64)*wavelength*a/(2*plane.aperture_width)
        lens_plane = DoublePlane(len(p), pixel_size=float(p[1]-p[0]))
        lens = PropagatorSphericalLens(lens_plane, wavelength, focal, .0019)
        expected = propagate(lens(propagate(field, x, p, a)), p, x*(b/a), b)
        actual = SphericalImager(plane, wavelength, .0019, a, b, 2)(field)
        torch.testing.assert_close(actual, expected, rtol=1e-7, atol=1e-9)


def test_lcd1_and_geometry():
    cfg = Config.compact(samples=96, clear_aperture=.8e-3, backlight_radius=.002)
    assert [round(z*1000) for _, z in cfg.planes()] == [0, 100, 200, 350, 425]
    model = OpticalMul(cfg)
    x = torch.linspace(.1, .9, 8, dtype=torch.float64)
    w = torch.linspace(.1, .9, 32, dtype=torch.float64).view(4, 8)
    fields, powers = OpticalMul.angular_disk(cfg, .002)
    expected = OpticalMul(cfg, fields, powers)(x, w)
    torch.testing.assert_close(model(x, w), expected)
    camera = 4*model._mask(x.expand(4, -1)).square()*model._mask(w).square()
    torch.testing.assert_close(model.cell_powers(camera), w*x)
