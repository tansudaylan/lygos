#!/usr/bin/env python3
"""Animate TESS median-subtracted images and phase-folded target photometry."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
from tdpy.cli import add_plot_arguments
from tdpy.verbosity import print

import lygos


EXAMPLE_PATH = Path(__file__).resolve().parent
TARGETS = {
    "TOI-1233": {
        "tic_id": 260647166,
        "coordinates_deg": (186.57454836, -51.36283725),  # [deg]
        "sector": 10,
        "period_days": 3.79523,  # [day]
        "epoch_bjd": 2458572.1128,  # [day]
        "ephemeris_reference": "Daylan et al. (2021a)",
        "ephemeris_doi": "10.3847/1538-3881/abd73e",
        "signal_type": "Planet b transit",
    },
    "WASP-121 b": {
        "tic_id": 22529346,
        "coordinates_deg": (107.60025252, -39.09738071),  # [deg]
        "sector": 7,
        "period_days": 1.2749255,  # [day]
        "epoch_bjd": 2458504.748003,  # [day]
        "ephemeris_reference": "Daylan et al. (2021b)",
        "ephemeris_doi": "10.3847/1538-3881/abd8d2",
        "signal_type": "Transit and orbital phase curve",
    },
}
BTJD_OFFSET_DAYS = 2457000.0  # [day]


def phase_fold_aperture_light_curve(light_curve, period_days: float, epoch_btjd: float,
                                    *, bin_count: int = 60) -> dict[str, np.ndarray]:
    """Return normalized exposure and median-binned orbital-phase photometry."""
    time = np.asarray(light_curve["time"], dtype=float)  # [day]
    flux = np.asarray(light_curve["flux"], dtype=float)
    errors = np.asarray(light_curve["flux_error"], dtype=float)
    quality = np.asarray(light_curve["quality"], dtype=int)
    if (time.ndim != 1 or flux.shape != time.shape or errors.shape != time.shape
            or quality.shape != time.shape or not np.isfinite([period_days, epoch_btjd]).all()
            or period_days <= 0.0 or bin_count < 4):
        raise ValueError("Light-curve arrays, orbital period, and phase bins must be valid")
    keep = (quality == 0) & np.isfinite(time) & np.isfinite(flux) & np.isfinite(errors)
    median_flux = float(np.median(flux[keep]))
    if not np.isfinite(median_flux) or median_flux <= 0.0:
        raise ValueError("Aperture light curve requires a positive median flux")
    phase = (time[keep] - epoch_btjd + 0.5 * period_days) % period_days / period_days - 0.5
    normalized_flux = flux[keep] / median_flux
    normalized_error = errors[keep] / median_flux
    edges = np.linspace(-0.5, 0.5, bin_count + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    binned_flux = np.full(bin_count, np.nan)
    binned_error = np.full(bin_count, np.nan)
    counts = np.zeros(bin_count, dtype=int)
    indices = np.clip(np.digitize(phase, edges) - 1, 0, bin_count - 1)
    for index in range(bin_count):
        selected = indices == index
        if not selected.any():
            continue
        counts[index] = int(selected.sum())
        binned_flux[index] = float(np.median(normalized_flux[selected]))
        binned_error[index] = float(np.sqrt(np.sum(normalized_error[selected] ** 2)) / selected.sum())
    return {
        "phase": phase,
        "normalized_flux": normalized_flux,
        "normalized_error": normalized_error,
        "binned_phase": centers,
        "binned_flux": binned_flux,
        "binned_error": binned_error,
        "bin_counts": counts,
    }


def run_target(target_name: str, *, output_directory: Path | None = None,
               cache_directory: Path | None = None, image_size: int = 15,  # [pixel]
               aperture_radius: float = 2.5,  # [pixel]
               max_frames: int = 160,
               time_tag: str | None = None, typeplotback: str = "white",
               typefileplot: str = "png") -> dict[str, object]:
    """Retrieve one public TESSCut stack and publish residual-image and phase plots."""
    if target_name not in TARGETS:
        raise ValueError(f"target_name must be one of {tuple(TARGETS)}")
    if image_size < 5 or image_size % 2 != 1 or aperture_radius <= 0 or max_frames < 1:
        raise ValueError("Image size, aperture radius, and frame count must be positive and valid")
    if typeplotback not in {"white", "dark"}:
        raise ValueError("typeplotback must be white or dark")
    if typefileplot not in {"png", "pdf"}:
        raise ValueError("typefileplot must be png or pdf")
    time_tag = (datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
                if time_tag is None else time_tag)
    if not isinstance(time_tag, str) or not re.fullmatch(r"\d{8}_\d{6}", time_tag):
        raise ValueError("time_tag must use YYYYMMDD_HHMMSS")
    datetime.strptime(time_tag, "%Y%m%d_%H%M%S")
    target = TARGETS[target_name]
    cache_directory = Path(cache_directory) if cache_directory is not None else lygos.get_cache_path("tess")
    coordinate = tuple(target["coordinates_deg"])  # [deg]
    stacks = lygos.get_tess_cutout(
        coordinate, sector=target["sector"], size=image_size, cache_dir=cache_directory,
    )
    if len(stacks) != 1:
        raise ValueError(f"Expected one TESSCut stack for {target_name} Sector {target['sector']}")
    stack = stacks[0].good().sorted()
    if stack.wcs is None:
        raise ValueError("TESSCut image stack must include its celestial WCS")
    target_pixel = stack.pixel_of(lygos.resolve_coordinate(coordinate))  # [pixel]
    aperture = stack.circular_aperture(aperture_radius, center=target_pixel)
    light_curve = stack.aperture_photometry(aperture)
    epoch_btjd = float(target["epoch_bjd"]) - BTJD_OFFSET_DAYS  # [day]
    folded = phase_fold_aperture_light_curve(light_curve, target["period_days"], epoch_btjd)

    output_directory = Path(output_directory) if output_directory is not None else EXAMPLE_PATH / "visuals"
    output_directory.mkdir(parents=True, exist_ok=True)
    slug = "toi1233" if target_name == "TOI-1233" else "wasp121b"
    stem = f"{slug}_sector{target['sector']}_{time_tag}"
    animation_path = output_directory / f"{stem}_median_subtracted.gif"
    phase_curve_path = output_directory / f"{stem}_phase_folded.{typefileplot}"
    manifest_path = output_directory / f"{stem}_provenance.json"
    if any(path.exists() for path in (animation_path, phase_curve_path, manifest_path)):
        raise FileExistsError(stem)
    animation_light_curve = {
        "time": light_curve["time"],
        "flux": light_curve["flux"],
        "quality": light_curve["quality"],
    }
    print(f"Writing to {animation_path}...")
    lygos.animate_stack(
        stack,
        animation_path,
        aperture=aperture,
        light_curve=animation_light_curve,
        difference=True,
        max_frames=max_frames,
        title=f"{target_name}, TESS Sector {target['sector']}",
        typeplotback=typeplotback,
    )
    color = "black" if typeplotback == "white" else "white"
    figure, axes = plt.subplots(2, 1, figsize=(7.0, 6.0), sharex=True, constrained_layout=True)
    axes[0].plot(folded["phase"], folded["normalized_flux"],
                 ".", ms=2, alpha=0.3, color=color, label="Individual exposures")
    axes[0].axvline(0.0, color="#007360", linestyle="--", linewidth=1.0,
                    label=f"Transit epoch ({target['ephemeris_reference']})")
    axes[0].set(ylabel="Relative aperture flux",
                title=f"{target_name}, TESS Sector {target['sector']}, {target['signal_type']}")
    axes[0].legend(frameon=False)
    populated = folded["bin_counts"] > 0
    bin_flux = folded["binned_flux"][populated]
    bin_error = folded["binned_error"][populated]
    axes[1].errorbar(folded["binned_phase"][populated], bin_flux,
                     yerr=bin_error, fmt="o", ms=3, capsize=1,
                     color=color, label="Median phase bins")
    axes[1].axvline(0.0, color="#007360", linestyle="--", linewidth=1.0)
    lower = float(np.min(bin_flux - bin_error))
    upper = float(np.max(bin_flux + bin_error))
    padding = max(0.05 * (upper - lower), np.finfo(float).eps)
    axes[1].set(xlim=(-0.5, 0.5), ylim=(lower - padding, upper + padding),
                xlabel="Orbital phase", ylabel="Relative aperture flux",
                title="Phase-binned median with propagated photometric errors")
    for axis in axes:
        axis.grid(False)
    from tdpy.plotting import save_figure

    print(f"Writing to {phase_curve_path}...")
    save_figure(figure, phase_curve_path, typefileplot=typefileplot, typeplotback=typeplotback,
                close_figure=True)
    source_path = Path(stack.metadata.get("path", ""))
    if source_path.is_file():
        print(f"Reading from {source_path}...")
        source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
    else:
        source_hash = None
    manifest = {
        "target": target_name,
        "tic_id": target["tic_id"],
        "sector": target["sector"],
        "coordinates_deg": list(target["coordinates_deg"]),
        "period_days": target["period_days"],
        "epoch_bjd": target["epoch_bjd"],
        "ephemeris_reference": target["ephemeris_reference"],
        "ephemeris_doi": target["ephemeris_doi"],
        "input_name": source_path.name if source_path.name else None,
        "input_source": stack.metadata.get("source", "unspecified"),
        "input_sha256": source_hash,
        "good_frames": len(stack),
        "image_shape": list(stack.flux.shape[1:]),
        "aperture_pixels": int(aperture.sum()),
        "signal_type": target["signal_type"],
        "nonempty_phase_bins": int(populated.sum()),
        "phase_bin_error": "Quadrature propagation of per-exposure uncertainties; temporal correlations are not modeled",
        "animation": animation_path.name,
        "phase_curve": phase_curve_path.name,
        "phase_curve_format": typefileplot,
        "difference_reference": "Per-pixel temporal median over selected good frames",
        "interpretation": "Observed TESSCut image residuals and aperture photometry; the phase-folded light curve is not a new transit or phase-curve detection.",
    }
    print(f"Writing to {manifest_path}...")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"stack": stack, "aperture": aperture, "light_curve": light_curve, "folded": folded,
            "animation_path": animation_path, "phase_curve_path": phase_curve_path,
            "manifest_path": manifest_path, "manifest": manifest}


def run_examples(*, output_directory: Path | None = None, cache_directory: Path | None = None,
                 time_tag: str | None = None, typeplotback: str = "white",
                 typefileplot: str = "png") -> list[dict[str, object]]:
    """Generate median-subtracted images and folded curves for both target systems."""
    results = []
    for target_name in TARGETS:
        results.append(run_target(
            target_name, output_directory=output_directory, cache_directory=cache_directory,
            time_tag=time_tag, typeplotback=typeplotback, typefileplot=typefileplot,
        ))
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_plot_arguments(parser)
    parser.add_argument("--target", choices=("TOI-1233", "WASP-121 b", "both"), default="both")
    parser.add_argument("--cache-directory", type=Path)
    parser.add_argument("--output-directory", type=Path)
    parser.add_argument("--image-size", type=int, default=15)
    parser.add_argument("--aperture-radius", type=float, default=2.5)
    parser.add_argument("--max-frames", type=int, default=160)
    parser.add_argument("--time-tag")
    parser.add_argument("--typeplotback", choices=("white", "dark"), default="white")
    arguments = parser.parse_args(argv)
    target_names = tuple(TARGETS) if arguments.target == "both" else (arguments.target,)
    results = [run_target(
        name, output_directory=arguments.output_directory, cache_directory=arguments.cache_directory,
        image_size=arguments.image_size, aperture_radius=arguments.aperture_radius,
        max_frames=arguments.max_frames, time_tag=arguments.time_tag,
        typeplotback=arguments.typeplotback, typefileplot=arguments.typefileplot,
    ) for name in target_names]
if __name__ == "__main__":
    main()