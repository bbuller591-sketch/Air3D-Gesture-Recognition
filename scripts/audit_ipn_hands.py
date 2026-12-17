#!/usr/bin/env python3
"""Full read-only audit for IPN HandS temporal and GT landmark archives."""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import re
import zipfile
from pathlib import Path


FRAME_RE = re.compile(r"_(\d{6})\.jpg$", re.IGNORECASE)


def find_member(names, suffix):
    suffix = suffix.lower()
    hits = [n for n in names if n.lower().endswith(suffix)]
    return hits[0] if hits else None


def read_text_member(zf, member):
    return zf.read(member).decode("utf-8-sig", errors="replace")


def parse_split(zf, names, suffix):
    member = find_member(names, suffix)
    if not member:
        return set(), None
    values = set()
    for line in read_text_member(zf, member).splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            values.add(Path(line).stem.lower())
    return values, member


def parse_temporal_file(text):
    rows = []
    for line in text.splitlines():
        line = line.strip().replace(";", ",")
        if not line or line.startswith("#"):
            continue
        nums = re.findall(r"-?\d+", line)
        if len(nums) >= 3:
            cid, start, end = map(int, nums[:3])
            rows.append((cid, start, end))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations-zip", required=True, type=Path)
    ap.add_argument("--landmarks-zip", required=True, type=Path)
    ap.add_argument("--max-landmark-files", type=int, default=8,
                    help="Number of per-video detail records to include; all JSON files are audited regardless")
    ap.add_argument("--landmarks-label", default="landmarks_gt",
                    help="Name used for the landmark archive in the audit report")
    ap.add_argument("--output", type=Path, default=Path("outputs/ipn_hands_audit.json"))
    args = ap.parse_args()

    report = {"archives": {}, "temporal": {}, "landmarks": {}}
    frame_counts = {}
    split_videos = set()

    with zipfile.ZipFile(args.annotations_zip) as zf:
        names = zf.namelist()
        report["archives"]["annotations"] = {
            "file_count": len(names),
            "bytes": args.annotations_zip.stat().st_size,
            "sha256": hashlib.sha256(args.annotations_zip.read_bytes()).hexdigest(),
            "sample_members": names[:20],
        }
        train, train_member = parse_split(zf, names, "splits/train_list.txt")
        test, test_member = parse_split(zf, names, "splits/test_list.txt")
        split_videos = train | test
        report["splits"] = {
            "train_member": train_member,
            "test_member": test_member,
            "train_videos": len(train),
            "test_videos": len(test),
            "overlap": sorted(train & test),
        }

        class_member = find_member(names, "classes.txt")
        classes = {}
        if class_member:
            for i, line in enumerate(read_text_member(zf, class_member).splitlines()):
                line = line.strip()
                if line:
                    parts = re.split(r"[,\t ]+", line, maxsplit=1)
                    if len(parts) == 2 and parts[0].isdigit():
                        classes[int(parts[0])] = parts[1]
                    else:
                        classes[i] = line
        report["classes"] = classes

        frame_count_member = find_member(names, "frame_counts.csv")
        if frame_count_member:
            for row in csv.DictReader(read_text_member(zf, frame_count_member).splitlines()):
                video = Path(row["video"]).stem.lower()
                frame_counts[video] = int(row["frames_ipnhands"])

        temporal_files = [
            n for n in names
            if "temporal_annotations/" in n.lower() and n.lower().endswith(".txt")
        ]
        class_segments = collections.Counter()
        class_frames = collections.Counter()
        total_segments = 0
        invalid_segments = []
        video_segment_counts = {}
        temporal_video_frames = {}
        for member in temporal_files:
            rows = parse_temporal_file(read_text_member(zf, member))
            stem = Path(member).stem.lower()
            video_segment_counts[stem] = len(rows)
            total_segments += len(rows)
            total_frames = 0
            expected_start = 1
            for cid, start, end in rows:
                class_segments[cid] += 1
                if end < start or start < 1:
                    invalid_segments.append((member, cid, start, end))
                else:
                    n = end - start + 1
                    class_frames[cid] += n
                    total_frames += n
                    if start != expected_start:
                        invalid_segments.append((member, "gap_or_overlap", expected_start, start))
                    expected_start = end + 1
            temporal_video_frames[stem] = total_frames
            if stem in frame_counts and total_frames != frame_counts[stem]:
                invalid_segments.append((member, "frame_count_mismatch", total_frames, frame_counts[stem]))
        report["temporal"] = {
            "annotation_files": len(temporal_files),
            "total_segments": total_segments,
            "total_annotated_frames": int(sum(class_frames.values())),
            "segments_per_class": dict(sorted(class_segments.items())),
            "frames_per_class": dict(sorted(class_frames.items())),
            "invalid_segments_sample": invalid_segments[:20],
            "invalid_segment_or_coverage_count": len(invalid_segments),
            "videos_missing_temporal_annotation": sorted(split_videos - set(video_segment_counts)),
            "videos_missing_frame_counts": sorted(split_videos - set(frame_counts)),
        }

    with zipfile.ZipFile(args.landmarks_zip) as zf:
        names = zf.namelist()
        json_members = [n for n in names if n.lower().endswith(".json")]
        json_by_stem = {Path(n).stem.lower(): n for n in json_members}
        report["archives"][args.landmarks_label] = {
            "file_count": len(names),
            "json_count": len(json_members),
            "bytes": args.landmarks_zip.stat().st_size,
            "sha256": hashlib.sha256(args.landmarks_zip.read_bytes()).hexdigest(),
            "sample_members": names[:20],
        }

        total_video_frames = 0
        total_hand_instances = 0
        frames_without_hand = 0
        frames_with_multiple_hands = 0
        handedness = collections.Counter()
        point_counts = collections.Counter()
        bad_frame_names = []
        bad_hands = []
        per_video_mismatches = []
        xy_min = [float("inf"), float("inf")]
        xy_max = [float("-inf"), float("-inf")]
        z_min = float("inf")
        z_max = float("-inf")
        sample_stats = []

        for member in json_members:
            try:
                obj = json.loads(zf.read(member))
                video = Path(member).stem.lower()
                indices = []
                video_hands = 0
                video_empty = 0
                video_multi = 0
                video_bad_hands = 0
                for frame_name, frame in obj.items():
                    match = FRAME_RE.search(frame_name)
                    if match:
                        indices.append(int(match.group(1)))
                    else:
                        bad_frame_names.append((member, frame_name))
                    hands = frame.get("hand_landmarks") or []
                    if not hands:
                        frames_without_hand += 1
                        video_empty += 1
                    if len(hands) >= 2:
                        frames_with_multiple_hands += 1
                        video_multi += 1
                    for hand in hands:
                        total_hand_instances += 1
                        video_hands += 1
                        handedness[str(hand.get("handedness", "Unknown"))] += 1
                        lm = hand.get("landmarks", {})
                        point_counts[len(lm)] += 1
                        if len(lm) != 21:
                            bad_hands.append((member, frame_name, len(lm)))
                            video_bad_hands += 1
                        for i in range(21):
                            value = lm.get(str(i))
                            if value is None or len(value) < 3:
                                continue
                            x, y, z = map(float, value[:3])
                            xy_min[0] = min(xy_min[0], x)
                            xy_min[1] = min(xy_min[1], y)
                            xy_max[0] = max(xy_max[0], x)
                            xy_max[1] = max(xy_max[1], y)
                            z_min = min(z_min, z)
                            z_max = max(z_max, z)

                n_frames = len(obj)
                total_video_frames += n_frames
                expected = frame_counts.get(video)
                sorted_indices = sorted(indices)
                contiguous = (
                    len(sorted_indices) == n_frames
                    and sorted_indices == list(range(1, n_frames + 1))
                )
                if expected is None or n_frames != expected or not contiguous:
                    per_video_mismatches.append({
                        "video": video,
                        "json_frames": n_frames,
                        "frame_counts_expected": expected,
                        "frame_indices_contiguous_1based": contiguous,
                        "first_index": sorted_indices[0] if sorted_indices else None,
                        "last_index": sorted_indices[-1] if sorted_indices else None,
                    })
                if len(sample_stats) < args.max_landmark_files:
                    sample_stats.append({
                        "member": member,
                        "frames": n_frames,
                        "hands_total": video_hands,
                        "frames_without_hand": video_empty,
                        "frames_with_multiple_hands": video_multi,
                        "hands_not_21_points": video_bad_hands,
                    })
            except Exception as exc:
                per_video_mismatches.append({"member": member, "error": repr(exc)})

        report["landmarks"] = {
            "source": args.landmarks_label,
            "json_count": len(json_members),
            "total_frames": total_video_frames,
            "total_hand_instances": total_hand_instances,
            "frames_without_hand": frames_without_hand,
            "frames_without_hand_ratio": frames_without_hand / max(1, total_video_frames),
            "frames_with_multiple_hands": frames_with_multiple_hands,
            "handedness_counts": dict(handedness),
            "landmark_point_count_distribution": dict(point_counts),
            "xy_min": xy_min,
            "xy_max": xy_max,
            "z_min": z_min,
            "z_max": z_max,
            "frame_name_errors_sample": bad_frame_names[:20],
            "hands_not_21_points_sample": bad_hands[:20],
            "per_video_frame_mismatches_sample": per_video_mismatches[:30],
            "per_video_frame_mismatch_count": len(per_video_mismatches),
            "videos_missing_landmark_json": sorted(split_videos - set(json_by_stem)),
            "extra_landmark_json": sorted(set(json_by_stem) - split_videos),
            "sample_stats": sample_stats,
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
