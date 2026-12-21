"""Fit the shared composition and volume coefficients for all training seeds."""
import argparse
import json
from pathlib import Path

import torch

from mattune.guidance.fitting import fit
from mattune.guidance.volume import fingerprint
from mattune.provenance import provenance
from mattune.train.conditioned import TRAIN_SHA, load_network, training_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--calibration",type=Path,default=Path("results/density_control/calibration.json"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output path for guidance coefficients.")
    if not __debug__:
        parser.error("Run with assertions enabled for fit checks.")
    torch.set_num_threads(4)
    payload = json.loads(args.calibration.read_text())
    if isinstance(payload,dict):
        records = payload["records"]
        if payload["train_sha256"] != TRAIN_SHA or payload["records_sha256"] != fingerprint(records):
            parser.error("Local calibration split or records do not match their manifest.")
    elif fingerprint(payload) == "625d250559a75b4a5b366c9a4abe000ce883cf10f3552a0e5fc8ade102a513f6":
        records = payload
    else:
        parser.error("Expected the frozen records or the output of experiments.density_control.calibrate.")
    network, cfg = load_network(args.checkpoint)
    result = dict(provenance(), train_sha256=TRAIN_SHA, calibration_sha256=fingerprint(records),
                  seed=cfg.seed, settings=fit(network,training_rows(),records))
    args.out.parent.mkdir(exist_ok=True,parents=True)
    with args.out.open("x") as stream:
        json.dump(result,stream,allow_nan=False)


if __name__ == "__main__":
    main()
