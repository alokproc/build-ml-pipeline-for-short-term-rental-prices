#!/usr/bin/env python
"""Download a W&B artifact, perform basic cleaning, and log the result."""

import argparse
import logging
import os
import pandas as pd
import wandb


logging.basicConfig(level=logging.INFO, format="%(asctime)-15s %(message)s")
logger = logging.getLogger()


def go(args):
    run = wandb.init(job_type="basic_cleaning")
    run.config.update(args)

    logger.info(f"Downloading input artifact {args.input_artifact}")
    artifact_local_path = run.use_artifact(args.input_artifact).file()

    logger.info("Loading dataset into pandas DataFrame")
    df = pd.read_csv(artifact_local_path)

    logger.info(f"Filtering price between {args.min_price} and {args.max_price}")
    idx = df["price"].between(args.min_price, args.max_price)
    df = df[idx].copy()

    logger.info("Converting last_review column to datetime")
    df["last_review"] = pd.to_datetime(df["last_review"])

    logger.info("Filtering rows to NYC geographic boundaries")
    idx = df["longitude"].between(-74.25, -73.50) & df["latitude"].between(40.5, 41.2)
    df = df[idx].copy()

    output_csv = "clean_sample.csv"
    logger.info(f"Saving cleaned dataset ({len(df)} rows) to {output_csv}")
    df.to_csv(output_csv, index=False)

    logger.info(f"Uploading {args.output_artifact} to Weights & Biases")
    artifact = wandb.Artifact(
        args.output_artifact,
        type=args.output_type,
        description=args.output_description,
    )
    artifact.add_file(output_csv)
    run.log_artifact(artifact)
    artifact.wait()
    if os.path.exists(output_csv):
        os.remove(output_csv)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Perform basic data cleaning")

    parser.add_argument(
        "--input_artifact",
        type=str,
        help="Name of the input W&B artifact",
        required=True,
    )
    parser.add_argument(
        "--output_artifact",
        type=str,
        help="Name of the output W&B artifact",
        required=True,
    )
    parser.add_argument(
        "--output_type",
        type=str,
        help="Type of the output W&B artifact",
        required=True,
    )
    parser.add_argument(
        "--output_description",
        type=str,
        help="Description of the output W&B artifact",
        required=True,
    )
    parser.add_argument(
        "--min_price",
        type=float,
        help="Minimum acceptable nightly price",
        required=True,
    )
    parser.add_argument(
        "--max_price",
        type=float,
        help="Maximum acceptable nightly price",
        required=True,
    )

    args = parser.parse_args()
    go(args)
