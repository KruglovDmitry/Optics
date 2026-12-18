"""Run from the repository root with python -m experiments.check_compact [--device cuda]."""
import argparse
import torch
from source import Config, OpticalMul


def relative(value, reference):
    return float((value-reference).norm()/reference.norm())


def measure(config, device, verify=False):
    model = OpticalMul(config, checkpoint_modes=True).to(device)
    def ramp(n):
        return torch.linspace(.2, .8, n, device=device, dtype=torch.float64)

    x = ramp(config.columns).requires_grad_()
    w = ramp(config.rows*config.columns).reshape(config.rows, -1).requires_grad_()
    target = ramp(config.rows).flip(0)
    image = model.camera_intensity(x, w)
    cells = model.cell_powers(image)
    y = cells.sum(1)
    loss = (y-target).square().mean()
    gx, gw = torch.autograd.grad(loss, (x, w))
    grad = torch.cat((gx, gw.flatten()))
    with torch.no_grad():
        gain = cells/(x*w)
        print(f"{config.samples} pad={config.fft_padding} modes={config.backlight_radial}x{config.backlight_azimuthal}"
              f" y={y.tolist()} err_Wx={relative(y,w@x):.6g} gain={gain.min():.5g}..{gain.max():.5g}")
        if verify:
            for i, v in enumerate((x, w)):
                direction = torch.cos(torch.arange(v.numel(), device=device, dtype=x.dtype)).reshape_as(v)
                exact = ((gx, gw)[i]*direction).sum()
                def evaluate(step):
                    args = [x, w]
                    args[i] = v + step*direction
                    return (model(*args)-target).square().mean()
                eps = 1e-4
                fd = (evaluate(eps)-evaluate(-eps))/(2*eps)
                print(f"  derivative {'x' if i == 0 else 'W'}: autograd={exact:.10g} FD={fd:.10g}")
                torch.testing.assert_close(fd, exact, rtol=1e-5, atol=1e-8)
        return y.detach().cpu(), grad.cpu(), gain.cpu()


def compare(a, b):
    errors = [relative(old, new) for old, new in zip(a, b)]
    print("  changes vs finer: y={:.5g} grad={:.5g} cell_gain={:.5g}".format(*errors))
    return max(errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    previous = None
    base = None
    for samples in (2304, 2688, 3072, 3456):
        current = measure(Config.compact(samples=samples), args.device, samples == 2304)
        if samples == 2304:
            base = current
        if previous is not None:
            err = compare(previous, current)
        previous = current
    print("last spatial step <1%:", err < .01)
    padded = measure(Config.compact(fft_padding=3), args.device)
    padding_error = compare(base, padded)
    print("padding step <1%:", padding_error < .01)
    angular = measure(Config.compact(backlight_radial=3, backlight_azimuthal=16), args.device)
    angle_error = compare(base, angular)
    print("angular step <1%:", angle_error < .01)
    if not all(error < .01 for error in (err, padding_error, angle_error)):
        raise SystemExit("Convergence threshold exceeded")
