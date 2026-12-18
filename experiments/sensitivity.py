"""Compare optical gradients against ideal vector-Jacobian products."""
import csv
import time
from pathlib import Path
import torch
from source import Config, OpticalMul

torch.set_num_threads(3)
torch.set_default_dtype(torch.float64)


def run(rows, columns, diameter, radius, radial=2, angular=12, samples=2304,
        pixel_count=6, seed=42):
    cfg = Config.compact(rows=rows, columns=columns, samples=samples,
                         cell_pixels=pixel_count, pitch_pixels=2*pixel_count,
                         clear_aperture=diameter/1000, backlight_radius=radius/1000,
                         backlight_radial=radial, backlight_azimuthal=angular)
    model = OpticalMul(cfg).cuda()
    rng = torch.Generator().manual_seed(seed)
    x = (.2+.6*torch.rand(columns, generator=rng)).cuda().requires_grad_()
    w = (.2+.6*torch.rand((rows, columns), generator=rng)).cuda().requires_grad_()
    delta = torch.randn(rows, generator=rng).cuda()
    delta /= delta.norm()
    # The vector-Jacobian product is linear in mode power for fixed upstream delta.
    # Accumulate separately to keep peak VRAM independent of the quadrature order.
    cells, gradx, gradw = [], [], []
    for direction in model.directions:
        field = model._plane_wave(cfg, model.coordinate, direction)
        signal = model.cell_powers(model.camera_intensity(x, w, source_field=field))
        gx, gw = torch.autograd.grad(signal.sum(1) @ delta, (x, w))
        cells.append(signal.detach())
        gradx.append(gx)
        gradw.append(gw)
    profiles = {'disk': model.mode_powers}
    if radius:
        gaussian = model.mode_powers*torch.exp(-2*(model.directions.square().sum(1)/cfg.backlight_radius**2))
        profiles['gaussian'] = gaussian/gaussian.sum()
    for profile, powers in profiles.items():
        def average(values):
            return torch.tensordot(powers, torch.stack(values), dims=1)
        signal, gx, gw = map(average, (cells, gradx, gradw))
        gain = signal/(x*w)
        corners = gain[[0,0,-1,-1],[0,-1,0,-1]]
        result = dict(rows=rows, cols=columns, cell=pixel_count, D_mm=diameter, angle_mrad=radius,
                      profile=profile, radial=radial, angular=angular, grid=samples, seed=seed,
                      corner=corners.mean().item(), minimum=gain.min().item(),
                      center=gain[rows//2,columns//2].item())
        for name, actual, ideal in [('y',signal.sum(1),w@x),('gx',gx,w.T@delta),
                                    ('gW',gw,delta[:,None]*x)]:
            actual, ideal = actual.flatten(), ideal.flatten()
            result['err_'+name] = ((actual-ideal).norm()/ideal.norm()).item()
            result['cos_'+name] = ((actual@ideal)/(actual.norm()*ideal.norm())).item()
        assert all(torch.isfinite(torch.tensor(v)) for v in result.values() if not isinstance(v,str))
        yield result


def cases():
    for m in (4,8):
        for d in (22,20,16):
            for r in (0,10,20,40):
                yield (m,8,d,r)
    for r in (10,20,40):
        yield (8,8,22,r,2,12,2304,4)
    for m in (5,6,7,9,10):
        yield (m,m,22,10)
    for m in (12,14,16):
        yield (m,m,22,10,2,12,2304,3)
    for m in (4,8):
        for seed in (73,101):
            yield (m,8,22,10,2,12,2304,6,seed)
        yield (m,8,22,10,2,12,3072)
        yield (m,8,22,10,4,24)
        yield (m,8,22,40,4,24)


def extra_cases():
    for m,c in [(9,4),(10,4),(13,3),(18,2),(19,2),(20,2)]:
        yield (m,m,22,10,2,12,2304,c)
    for m,c in [(8,4),(12,3),(18,2)]:
        for seed in (73,101):
            yield (m,m,22,10,2,12,2304,c,seed)
        yield (m,m,22,10,2,12,3072,c)
    for r in (20,40):
        for m,c in [(4,6),(8,6),(8,4)]:
            yield (m,8,22,r,5,32,2304,c)


def collect(path, series):
    start = time.monotonic()
    with path.open('x', newline='') as out:
        writer = None
        for args in series():
            for row in run(*args):
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                out.flush()
            print(round(time.monotonic()-start,1), args, flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    out = parser.parse_args().out.resolve()
    if Path(__file__).resolve().parents[1] in (out, *out.parents):
        parser.error('Choose an output directory outside the project')
    out.mkdir(parents=True)
    collect(out/'sweep.csv', cases)
    collect(out/'extra.csv', extra_cases)
