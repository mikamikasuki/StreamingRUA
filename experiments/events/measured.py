"""Convert the published numerical outcomes to the revision evaluation schema."""

import csv
import json
from pathlib import Path


def records():
    path = Path(__file__).resolve().parents[2] / "data" / "live.csv"
    with path.open() as f:
        for row in csv.DictReader(f):
            i, s, k = (int(row[j]) for j in ("i", "s", "k"))
            arms = []
            for name, permission in [("now", 760), ("segment", 1220)]:
                event = {"permission_sim": permission}
                for field in ("apply_sim", "apply_wall", "motor_sim", "motion_sim"):
                    value = row[f"{name}_{field}"]
                    if value:
                        event[field] = float(value)
                arm = dict(name=name, events=[event], grades=[int(row[f"{name}_ok"])])
                if row[f"{name}_breach"]:
                    arm["breach_sim"] = float(row[f"{name}_breach"])
                arms.append(arm)
            update = dict(
                ack="not_required",
                answer=int(row["answer"]),
                capture_sim=760,
                capture_wall=0,
                kind="instruction",
                reply_wall=float(row["reply_ms"]),
                result_outstanding=bool(int(row["overlap"])),
                send_return_wall=float(row["send_ms"]),
                status="valid",
                truth=int(row["truth"]),
            )
            yield dict(
                version=1,
                block=f"placement-{i}",
                condition=f"k={k:02}",
                cut_sim=1220,
                end_sim=2400,
                id=f"live-{i}-{s}-{k}",
                mode="native",
                receivers=arms,
                task="pin-2.4s",
                service="gemini-robotics-er-2-streaming-preview",
                updates=[update],
            )


if __name__ == "__main__":
    from revision import aggregate

    print(json.dumps(aggregate(list(records())), indent=2))
