#!/usr/bin/env python3
"""Audit the official IPN HandS temporal annotation archive."""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import re
import zipfile
from pathlib import Path


EXPECTED_SHA256 = "4686a2ebf70a6036166c261bc6992d050cfba08c3b18edcdd460b3fa9f30ec71"


def read_lines(zf, member):
    return zf.read(member).decode("utf-8-sig").splitlines()


def read_split(zf, member):
    return [line.strip() for line in read_lines(zf, member) if line.strip() and not line.startswith("#")]


def parse_segments(zf, member):
    rows = []
    for row in csv.reader(read_lines(zf, member)):
        if len(row) < 3:
            continue
        try:
            class_id, start, end = map(lambda x: int(x.strip()), row[:3])
        except ValueError:
            continue
        rows.append((class_id, start, end))
    return rows


def subject_id(video_stem):
    parts = video_stem.split("_")
    if len(parts) < 3:
        raise ValueError(f"Unexpected video naming pattern: {video_stem}")
    return "_".join(parts[:2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations-zip", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=Path("outputs/ipn_annotation_audit.json"))
    args = ap.parse_args()

    digest = hashlib.sha256(args.annotations_zip.read_bytes()).hexdigest()
    report = {
        "archive": {
            "path": str(args.annotations_zip),
            "bytes": args.annotations_zip.stat().st_size,
            "sha256": digest,
            "published_sha256": EXPECTED_SHA256,
            "sha256_matches_published_readme": digest == EXPECTED_SHA256,
        }
    }

    with zipfile.ZipFile(args.annotations_zip) as zf:
        names = zf.namelist()
        train = read_split(zf, "splits/train_list.txt")
        test = read_split(zf, "splits/test_list.txt")
        train_set, test_set = set(train), set(test)

        train_subjects = collections.defaultdict(list)
        test_subjects = collections.defaultdict(list)
        for video in train:
            train_subjects[subject_id(video)].append(video)
        for video in test:
            test_subjects[subject_id(video)].append(video)

        classes = {}
        for row in csv.DictReader(read_lines(zf, "classes.txt")):
            classes[int(row["id"])] = {"code": row["code"], "gesture": row["gesture"]}

        frame_counts = {}
        for row in csv.DictReader(read_lines(zf, "frame_counts.csv")):
            video = Path(row["video"]).stem
            frame_counts[video] = {
                "set": row["set"].strip().lower(),
                "frames_ipnhands": int(row["frames_ipnhands"]),
                "frames_ipnhand_original": int(row["frames_ipnhand_original"]),
            }

        temporal_members = [
            n for n in names
            if n.startswith("temporal_annotations/") and n.lower().endswith(".txt")
        ]
        temporal_by_stem = {Path(n).stem: n for n in temporal_members}
        split_counts = {}
        all_errors = []
        all_segments = collections.Counter()
        all_frames = collections.Counter()
        split_segments = {name: collections.Counter() for name in ("train", "test")}
        split_frames = {name: collections.Counter() for name in ("train", "test")}

        for split_name, videos in (("train", train), ("test", test)):
            total_segments = 0
            total_frames = 0
            missing_annotations = []
            missing_frame_counts = []
            coverage_errors = []
            for video in videos:
                member = temporal_by_stem.get(video)
                if member is None:
                    missing_annotations.append(video)
                    continue
                meta = frame_counts.get(video)
                if meta is None:
                    missing_frame_counts.append(video)
                    continue
                rows = parse_segments(zf, member)
                total_segments += len(rows)
                covered = 0
                expected_start = 1
                for class_id, start, end in rows:
                    if start != expected_start:
                        coverage_errors.append({
                            "video": video, "expected_start": expected_start,
                            "actual_start": start, "class_id": class_id
                        })
                    if end < start:
                        coverage_errors.append({"video": video, "invalid": [class_id, start, end]})
                        continue
                    n = end - start + 1
                    covered += n
                    expected_start = end + 1
                    all_segments[class_id] += 1
                    all_frames[class_id] += n
                    split_segments[split_name][class_id] += 1
                    split_frames[split_name][class_id] += n
                total_frames += covered
                if covered != meta["frames_ipnhands"] or expected_start != meta["frames_ipnhands"] + 1:
                    coverage_errors.append({
                        "video": video,
                        "annotated_coverage": covered,
                        "expected_frames": meta["frames_ipnhands"],
                        "last_expected_start": expected_start,
                    })
                if meta["set"] != split_name:
                    all_errors.append({
                        "video": video, "split_list": split_name,
                        "frame_counts_set": meta["set"]
                    })
            split_counts[split_name] = {
                "videos": len(videos),
                "subjects": len(train_subjects if split_name == "train" else test_subjects),
                "segments": total_segments,
                "covered_frames": total_frames,
                "missing_annotations": missing_annotations,
                "missing_frame_counts": missing_frame_counts,
                "coverage_errors_sample": coverage_errors[:20],
                "coverage_error_count": len(coverage_errors),
                "segments_per_class": dict(sorted(split_segments[split_name].items())),
                "frames_per_class": dict(sorted(split_frames[split_name].items())),
            }

        report["classes"] = classes
        report["split_integrity"] = {
            "train_videos": len(train),
            "test_videos": len(test),
            "video_overlap": sorted(train_set & test_set),
            "train_subjects": len(train_subjects),
            "test_subjects": len(test_subjects),
            "subject_overlap": sorted(set(train_subjects) & set(test_subjects)),
            "train_videos_per_subject": dict(sorted(collections.Counter(map(len, train_subjects.values())).items())),
            "test_videos_per_subject": dict(sorted(collections.Counter(map(len, test_subjects.values())).items())),
            "all_annotation_videos": len(temporal_members),
            "all_frame_count_rows": len(frame_counts),
            "missing_in_train_list": sorted(set(frame_counts) - train_set - test_set)[:30],
            "missing_in_frame_counts": sorted((train_set | test_set) - set(frame_counts))[:30],
            "split_label_mismatches": all_errors[:20],
        }
        report["split_counts"] = split_counts
        report["all_data"] = {
            "segments_per_class": dict(sorted(all_segments.items())),
            "frames_per_class": dict(sorted(all_frames.items())),
            "total_segments": int(sum(all_segments.values())),
            "total_annotated_frames": int(sum(all_frames.values())),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
