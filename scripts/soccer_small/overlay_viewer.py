"""Interactive playback of two independent T1 policy rollouts in one scene.

Run using the existing visualization environment, not the legacy training env:
.venv-soccer-viewer/bin/python -m scripts.soccer_small.overlay_viewer --recordings ...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import viser
from viser.extras import ViserUrdf

from .common import UPSTREAM, write_json


SPEEDS = {"静止球 · 0 m/s": "0", "滚动球 · 0.3 m/s": "03", "滚动球 · 0.5 m/s": "05"}
COLORS = {"author": (45, 143, 255), "ours": (238, 166, 63)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--port", type=int, default=16008)
    args = parser.parse_args()
    folder = args.recordings.resolve()
    verified = json.loads((folder / "paired_conditions.json").read_text())
    if not verified["passed"]:
        raise ValueError("Paired initial conditions have not been verified")
    recordings = {}
    for tag in SPEEDS.values():
        recordings[tag] = {}
        for who in ("author", "ours"):
            base = folder / (who + "_v" + tag)
            meta = json.loads((base / "result.json").read_text())
            with np.load(base / "trajectory.npz") as data:
                recordings[tag][who] = {"meta": meta, **{k: data[k] for k in data.files}}
        a, b = (recordings[tag][who]["meta"] for who in ("author", "ours"))
        for key in ("initial_state_observation_sha256", "physics_tensors_sha256"):
            if a[key] != b[key]:
                raise ValueError("Comparison conditions differ: " + key)
    ours_meta = recordings["0"]["ours"]["meta"]
    ours_iteration = ours_meta["source_global_update"]
    ours_title = "你的 · {}轮 · 实体".format(ours_iteration)
    gpu_replay = "GPU" in ours_meta["backend"]
    server = viser.ViserServer(host="127.0.0.1", port=args.port, label="T1 · 双策略叠加对比")
    server.gui.configure_theme(control_width="small", dark_mode=False,
                               show_logo=False, show_share_button=False, brand_color=(45, 122, 205))
    server.gui.main_panel.dock_left()
    server.gui.main_panel.set_width(240)
    server.scene.set_up_direction("+z")
    server.scene.world_axes.visible = False
    server.scene.add_grid("/field", width=16., height=11., cell_size=1., section_size=5.,
        plane_color=(39, 92, 65), plane_opacity=1., cell_color=(50, 108, 78),
        section_color=(60, 117, 87), cell_thickness=.4, section_thickness=.5,
        position=(0, 0, -.015), shadow_opacity=.16)

    def lines(name, segments, color, thickness=.02):
        return server.scene.add_line_segments(name, np.asarray(segments, dtype=np.float32),
            np.array(color, dtype=np.uint8), thickness=thickness)

    perimeter = [(-7,-4.5,.005),(7,-4.5,.005),(7,4.5,.005),(-7,4.5,.005),(-7,-4.5,.005)]
    marks = [[perimeter[i], perimeter[i+1]] for i in range(4)] + [[(0,-4.5,.005),(0,4.5,.005)]]
    theta = np.linspace(0, 2*np.pi, 65)
    ring = np.column_stack((np.cos(theta), np.sin(theta), np.full_like(theta,.005)))
    marks += [[ring[i],ring[i+1]] for i in range(len(ring)-1)]
    lines("/field_markings", marks, (220, 238, 224))
    goal = [[(7,-1.3,0),(7,-1.3,1)],[(7,1.3,0),(7,1.3,1)],[(7,-1.3,1),(7,1.3,1)],
            [(7.65,-1.3,0),(7.65,-1.3,1)],[(7.65,1.3,0),(7.65,1.3,1)],
            [(7.65,-1.3,1),(7.65,1.3,1)],[(7,-1.3,1),(7.65,-1.3,1)],[(7,1.3,1),(7.65,1.3,1)]]
    lines("/goal/posts", goal, (245,245,245), .045)
    net = [[(7.65,y,0),(7.65,y,1)] for y in np.arange(-1.3,1.31,.13)]
    net += [[(7.65,-1.3,z),(7.65,1.3,z)] for z in np.arange(0,1.01,.13)]
    lines("/goal/net",net,(164,190,175),.008)

    roots, robots, balls = {}, {}, {}
    for who in ("author", "ours"):
        roots[who] = server.scene.add_frame("/"+who, show_axes=False)
        color = (45/255,143/255,1.,.30) if who == "author" else (238/255,166/255,63/255,1.)
        robots[who] = ViserUrdf(server, UPSTREAM / "resources/T1.urdf",
                              root_node_name="/"+who+"/robot", mesh_color_override=color)
        server.scene.add_label("/"+who+"/label", "作者 · 蓝色透明" if who == "author" else ours_title,
                               position=(0,0,1.17 if who == "author" else 1.02))
        balls[who] = server.scene.add_icosphere("/balls/"+who, radius=.1, color=COLORS[who],
            opacity=.45 if who == "author" else 1., subdivisions=2)
    server.gui.add_markdown("## T1 策略叠加对比\n**蓝色透明：作者发布策略**  \n**金色实体：你的{}轮策略**".format(ours_iteration))
    speed = server.gui.add_dropdown("球速", list(SPEEDS), initial_value=list(SPEEDS)[0])
    trial = server.gui.add_dropdown("固定试次", ["1 / 4","2 / 4","3 / 4","4 / 4"], initial_value="1 / 4")
    playing = server.gui.add_checkbox("播放", True)
    loop = server.gui.add_checkbox("循环播放", True)
    rate = server.gui.add_dropdown("播放速度", ["0.25×","0.5×","1×","2×"], initial_value="1×")
    timeline = server.gui.add_slider("时间（秒）", min=0., max=12., step=.02, initial_value=0.)
    restart = server.gui.add_button("从头播放")
    ghost = server.gui.add_checkbox("显示作者（蓝色透明）", True)
    show_ours = server.gui.add_checkbox("显示你的策略（实体）", True)
    trails = server.gui.add_checkbox("显示完整球轨迹", False)
    opacity = server.gui.add_slider("作者透明度", min=.1,max=.75,step=.05,initial_value=.30)
    follow = server.gui.add_checkbox("跟随两台机器人", True)
    close = server.gui.add_button("近景看动作")
    wide = server.gui.add_button("全场看射门")
    outcome = server.gui.add_markdown("")
    replay_note = ("Isaac Gym GPU动作回放 · 与8192次对照相同256环境和种子，展示前4个固定试次。" if gpu_replay else
                   "Isaac Gym CPU动作回放 · 每档4个固定试次 · 用于看动作，不替代GPU大样本评估。")
    server.gui.add_markdown("同一起点、物理参数与初始观测已校验。两策略独立仿真，叠加模型互不碰撞。\n\n" +
        replay_note + "\n\n取消跟随后可拖动旋转、滚轮缩放。终止姿态保留，避免自动重置遮住跌倒。")

    state = {"time": 0., "last": None, "view": "close", "paths": [], "last_report": 0.}

    def camera(client, mode):
        if mode == "wide":
            client.camera.position = (9., -9., 6.5)
            client.camera.look_at = (2.5, 0., .3)
        else:
            client.camera.position = (3.8, -5., 2.7)
            client.camera.look_at = (1.8, -.65, .55)
        client.camera.fov = .85
        client.camera.up_direction = (0.,0.,1.)

    @server.on_client_connect
    def connected(client):
        camera(client,state["view"])

    @close.on_click
    def near(_):
        state["view"] = "close"
        follow.value = True
        for client in server.get_clients().values():camera(client,"close")

    @wide.on_click
    def far(_):
        state["view"] = "wide"
        follow.value = False
        for client in server.get_clients().values():camera(client,"wide")

    def selected():
        return recordings[SPEEDS[speed.value]], int(trial.value[0])-1

    def reset(_=None):
        state["time"] = 0.
        timeline.value = 0.
        state["last"] = None
        for item in state["paths"]:item.remove()
        state["paths"] = []
        pair, index = selected()
        duration = max(len(pair[who]["root"]) for who in pair) * .02 - .02
        timeline.max = duration
        summaries = []
        for who,label in (("author","作者"),("ours","你的")):
            event = pair[who]["meta"]["events"][index]
            result = "进球" if event["goal"] else "跌倒" if event["fall"] else "试次结束" if event["done"] else "回放窗口结束"
            kick = event["kick_time_s"]
            summaries.append("**{}**：{} · {}".format(label,result,"未检测到踢球" if kick is None else "踢球 {:.2f} s".format(kick)))
            path = pair[who]["ball"][:,index,:3].copy()
            path[:,2] = .018 if who == "author" else .025
            handle = lines("/paths/"+who, np.stack((path[:-1],path[1:]),axis=1),COLORS[who], .018)
            handle.visible = trails.value
            state["paths"].append(handle)
        outcome.content = "### 本次轨迹\n" + "  \n".join(summaries)

    speed.on_update(reset)
    trial.on_update(reset)

    @restart.on_click
    def again(_):
        reset()
        playing.value = True

    @timeline.on_update
    def scrub(event):
        if event.client is not None:
            playing.value = False
            state["time"] = timeline.value

    @trails.on_update
    def paths(_):
        for item in state["paths"]:item.visible = trails.value

    @opacity.on_update
    def transparency(_):
        for mesh in robots["author"]._meshes:mesh.opacity = opacity.value

    reset()
    write_json(folder/"viewer_manifest.json", {"url":"http://127.0.0.1:"+str(args.port),
        "authors_rgba":[45,143,255,.30],"ours_rgba":[238,166,63,1.],"checkpoint_global_update":ours_iteration,
        "matched_conditions":True,"backend":ours_meta["backend"], "independent_physics":True})
    last = time.monotonic()
    try:
        while True:
            now = time.monotonic()
            elapsed, last = min(now-last,.15), now
            pair,index = selected()
            if playing.value:
                state["time"] += elapsed*float(rate.value.rstrip("×"))
                if state["time"] > timeline.max + 1.5:
                    if loop.value:state["time"] = 0.
                    else:playing.value = False
                timeline.value = round(min(state["time"],timeline.max)/.02)*.02
            t = timeline.value
            signature = (speed.value,trial.value,t,ghost.value,show_ours.value)
            if signature != state["last"]:
                with server.atomic():
                    for who in ("author","ours"):
                        data = pair[who]
                        frame = min(round(t/.02),len(data["root"])-1)
                        root = data["root"][frame,index]
                        roots[who].position = root[:3]
                        roots[who].wxyz = root[[6,3,4,5]]
                        roots[who].visible = ghost.value if who == "author" else show_ours.value
                        joint_indices = [data["meta"]["joint_names"].index(n) for n in robots[who].get_actuated_joint_names()]
                        robots[who].update_cfg(data["joints"][frame,index,joint_indices])
                        balls[who].position = data["ball"][frame,index,:3]
                        balls[who].visible = roots[who].visible
                state["last"] = signature
                if follow.value:
                    center = np.mean([np.asarray(roots[who].position) for who in ("author","ours")],axis=0)
                    center[2] = .55
                    for client in server.get_clients().values():
                        # Camera state is echoed asynchronously from the browser.
                        # Reading a half-updated position/look_at pair here makes
                        # the follow distance drift on every render frame.
                        offset = np.array([2.,-4.35,2.15])
                        separation = np.linalg.norm(np.asarray(roots["author"].position)[:2] -
                                                    np.asarray(roots["ours"].position)[:2])
                        offset *= max(1., separation/2.5)
                        target = center
                        client.camera.position = target+offset
                        # Position updates also translate look_at in Viser;
                        # always apply the absolute target last.
                        client.camera.look_at = target
            if now-state["last_report"] > 1.:
                write_json(folder/"viewer_status.json", {"playing":playing.value,"time_seconds":t,
                    "speed":speed.value,"trial":trial.value,"clients":len(server.get_clients()),"wall_timestamp":time.time()})
                state["last_report"] = now
            time.sleep(.02)
    finally:
        server.stop()


if __name__ == "__main__":
    main()
