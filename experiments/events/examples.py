"""Eight synthetic records. No model, robot, or study outcomes."""

import json
from copy import deepcopy


def switched():
    return dict(
        version=1,
        id="switch",
        block="fixture-A",
        task="binary-route",
        service="synthetic",
        condition="switch",
        mode="synthetic",
        cut_sim=160,
        end_sim=820,
        epsilon_mm_s=1,
        updates=[
            dict(
                kind="draft",
                truth=-1,
                answer=-1,
                status="valid",
                ack="not_required",
                capture_sim=0,
                capture_wall=0,
                reply_wall=35,
                eligible_sim=35,
            ),
            dict(
                kind="switch",
                truth=1,
                answer=1,
                status="valid",
                ack="accepted",
                capture_sim=80,
                capture_wall=80,
                send_wall=81,
                ack_wall=126,
                reply_wall=120,
                eligible_sim=126,
                route="second_turn",
            ),
        ],
        receivers=[
            dict(
                name="immediate",
                events=[
                    dict(
                        permission_sim=40, apply_sim=40, apply_wall=40, motor_sim=41, motion_sim=46
                    ),
                    dict(
                        permission_sim=80,
                        apply_sim=126,
                        apply_wall=126,
                        motor_sim=127,
                        motion_sim=132,
                        old=-1,
                        origin="service",
                        through_sim=367,
                        velocity=[[126, -140], [140, -78], [158, 0], [160, 1], [161, 5]],
                    ),
                ],
                grades=[1, 1, 0, 0],
            ),
            dict(
                name="defer",
                events=[
                    dict(
                        permission_sim=40, apply_sim=40, apply_wall=40, motor_sim=41, motion_sim=46
                    ),
                    dict(
                        permission_sim=268,
                        apply_sim=268,
                        apply_wall=268,
                        motor_sim=269,
                        motion_sim=275,
                        old=-1,
                        origin="service",
                        through_sim=367,
                        velocity=[[268, 0], [269, 0], [272, 7]],
                    ),
                ],
                grades=[1, 0, 0, 0],
            ),
        ],
    )


def cases():
    a = switched()
    yield a
    for status, ack in [
        ("partial", "accepted"),
        ("invalid", "accepted"),
        ("missing", "missing"),
        ("valid", "rejected"),
    ]:
        b = deepcopy(a)
        b["id"] = status + "-" + ack
        u = b["updates"][1]
        u.update(status=status, ack=ack, answer=1 if status == "valid" else None)
        u.pop("eligible_sim")
        if status == "missing":
            u.pop("reply_wall")
            u.pop("ack_wall")
        for arm in b["receivers"]:
            arm["events"][1] = {"permission_sim": arm["events"][1]["permission_sim"]}
            arm["grades"] = [0] * 4
        yield b
    c = deepcopy(a)
    c.update(id="wrong", block="fixture-B")
    c["updates"][1]["answer"] = -1
    for arm in c["receivers"]:
        arm["events"][1] = dict(permission_sim=arm["events"][1]["permission_sim"])
        arm["grades"] = [0, 0, 0, 1]
    yield c
    d = deepcopy(c)
    d.update(id="keep", condition="keep")
    d["updates"][1].update(kind="keep", truth=-1)
    yield d
    e = deepcopy(a)
    e.update(id="amend-twice", condition="amend-twice")
    e["updates"].append(
        dict(
            kind="correction",
            truth=-1,
            answer=-1,
            status="valid",
            ack="not_required",
            capture_sim=300,
            capture_wall=300,
            reply_wall=850,
            eligible_sim=None,
        )
    )
    for arm in e["receivers"]:
        arm["events"].append(dict(permission_sim=300))
        arm["grades"] = [None] * 4
    yield e


if __name__ == "__main__":
    for row in cases():
        print(json.dumps(row, sort_keys=True, separators=(",", ":")))
