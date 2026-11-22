import argparse
import csv
from io import BytesIO
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import qiskit
import qiskit_aer
from PIL import Image, ImageChops, ImageDraw, ImageFont
from matplotlib.font_manager import findfont
from qiskit import QuantumCircuit, qasm2, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator


THETA = 2 * np.arcsin(np.sqrt(0.1))
SEED = 20261122


def circuits():
    specs = [
        ("e1_2", "1.2", 2, [("x", 1)], [0, 1]),
        ("e1_3", "1.3", 1, [("h", 0)], [0]),
        ("f17a", "Рис. 17а", 2, [("h", 0), ("cx", 0, 1)], [0, 1]),
        ("f17b", "Рис. 17б", 2, [("h", 0), ("cx", 1, 0)], [0, 1]),
        ("f18a", "Рис. 18а", 2, [("x", 0), ("h", 1), ("h", 0), ("cx", 1, 0)], [0, 1]),
        ("f18b", "Рис. 18б", 2, [("x", 0), ("h", 1), ("h", 0), ("cx", 1, 0)], [0]),
        ("f19a", "Рис. 19а", 1, [], [0]),
        ("f19b", "Рис. 19б", 1, [("x", 0)], [0]),
        ("f19c", "Рис. 19в", 1, [("h", 0)], [0]),
        ("f19d", "Рис. 19г", 1, [("x", 0), ("h", 0)], [0]),
        ("f19e", "Рис. 19д", 1, [("rx", np.pi/3, 0)], [0]),
        ("f19f", "Рис. 19е", 1, [("rx", np.pi/3, 0), ("x", 0)], [0]),
        ("e2_1", "2.1", 1, [("h", 0)], [0]),
        ("e2_2a", "2.2 способ 1", 1, [("x", 0), ("h", 0)], [0]),
        ("e2_2b", "2.2 способ 2", 1, [("h", 0), ("z", 0)], [0]),
        ("e2_3", "2.3", 1, [("h", 0), ("z", 0), ("x", 0)], [0]),
        ("e2_4raw", "2.4 только RX", 1, [("rx", THETA, 0)], [0]),
        ("e2_4", "2.4 RX и S", 1, [("rx", THETA, 0), ("s", 0)], [0]),
        ("e2_5", "2.5", 1, [("ry", THETA, 0)], [0]),
        ("e2_6", "2.6", 1, [("u", THETA, 0, 0, 0)], [0]),
        ("e2_7raw", "2.7 только RX", 1, [("rx", -THETA, 0)], [0]),
        ("e2_7", "2.7 RX и S†", 1, [("rx", THETA, 0), ("sdg", 0)], [0]),
        ("e2_8", "2.8", 1, [("ry", -THETA, 0)], [0]),
        ("e2_9", "2.9", 1, [("u", THETA, np.pi, 0, 0)], [0]),
        ("e2_10", "2.10", 1, [("rx", THETA, 0), ("rz", np.pi/2, 0)], [0]),
        ("e2_11", "2.11 рис. 20", 1, [("rx", THETA, 0), ("h", 0)], [0]),
        ("e2_12", "2.12 рис. 21", 1, [("rx", THETA, 0), ("h", 0), ("h", 0)], [0]),
        ("e2_11real", "2.11 с коррекцией S", 1, [("rx", THETA, 0), ("s", 0), ("h", 0)], [0]),
        ("e2_12real", "2.12 с коррекцией S", 1, [("rx", THETA, 0), ("s", 0), ("h", 0), ("h", 0)], [0]),
        ("f22a", "Рис. 22а", 1, [("h", 0)], [0]),
        ("f22b", "Рис. 22б", 1, [("x", 0), ("h", 0)], [0]),
        ("f22c", "Рис. 22в", 1, [("h", 0), ("z", 0)], [0]),
        ("f23a", "Рис. 23а", 2, [("h", 0), ("h", 1)], [0, 1]),
        ("f23b", "Рис. 23б", 2, [("h", 0), ("x", 1), ("h", 1)], [0, 1]),
    ]
    result = {}
    for key, label, n, gates, measured in specs:
        qc = QuantumCircuit(n, len(measured), name=key)
        for gate, *args in gates:
            getattr(qc, gate)(*args)
        for c, q in enumerate(measured):
            qc.measure(q, c)
        result[key] = (qc, label, measured)
    return result


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    figs = out / "figures"
    qasm = out / "qasm"
    figs.mkdir(exist_ok=True)
    qasm.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    all_circuits = circuits()
    sim = AerSimulator(method="statevector")
    results = {}
    for i, (key, (qc, label, measured)) in enumerate(all_circuits.items()):
        state = Statevector.from_instruction(qc.remove_final_measurements(inplace=False))
        probs = state.probabilities_dict(qargs=measured)
        n = 512 if key.startswith("f18") else 1024
        seed = SEED + i
        compiled = transpile(qc, sim, optimization_level=0, seed_transpiler=SEED)
        counts = sim.run(compiled, shots=n, seed_simulator=seed).result().get_counts()
        # qelib1.inc names this gate u3; Qiskit U uses the same matrix.
        text = qasm2.dumps(qc).replace("\nu(", "\nu3(")
        (qasm / f"{key}.qasm").write_text(text, encoding="utf-8")
        restored = qasm2.loads(text)
        restored_state = Statevector.from_instruction(restored.remove_final_measurements(inplace=False))
        assert state.equiv(restored_state), key
        assert np.isclose(sum(probs.values()), 1), key
        assert sum(counts.values()) == n, key
        for k, count in counts.items():
            p = float(probs.get(k, 0))
            assert abs(count/n-p) <= 6*np.sqrt(p*(1-p)/n)+1/n, (key, k)
        a, b = state.data[:2]
        bloch = [2*(a.conjugate()*b).real, 2*(a.conjugate()*b).imag, abs(a)**2-abs(b)**2] if qc.num_qubits == 1 else None
        results[key] = {"label": label, "shots": n, "seed": seed,
                        "state": [[float(x.real), float(x.imag)] for x in state.data],
                        "probabilities": {k: float(v) for k,v in probs.items()},
                        "counts": {k: int(v) for k,v in counts.items()},
                        "bloch": [float(x) for x in bloch] if bloch is not None else None}
    a, b = np.sqrt(.9), np.sqrt(.1)
    for key in ["e2_4", "e2_5", "e2_6", "e2_10", "e2_12real"]:
        assert Statevector(np.array(results[key]["state"]) @ np.array([1,1j])).equiv([a,b]), key
    for key in ["e2_7", "e2_8", "e2_9"]:
        assert Statevector(np.array(results[key]["state"]) @ np.array([1,1j])).equiv([a,-b]), key
    assert np.isclose(results["e2_11"]["probabilities"]["1"], .5)
    assert np.isclose(results["e2_11real"]["probabilities"]["1"], .2)
    assert np.allclose(results["f18a"]["state"], [[.5,0],[-.5,0],[-.5,0],[.5,0]])

    series = []
    for j, n in enumerate([1,2,8,32,64,128,512,1024,8192]):
        c = sim.run(all_circuits["e1_3"][0], shots=n, seed_simulator=SEED+100+j).result().get_counts()
        assert sum(c.values()) == n
        series.append({"N":n,"n0":c.get("0",0),"n1":c.get("1",0),"f1":c.get("1",0)/n,"seed":SEED+100+j})
    meta = {"qiskit":qiskit.__version__,"qiskit_aer":qiskit_aer.__version__,"numpy":np.__version__,
            "matplotlib":matplotlib.__version__,"theta":float(THETA),"base_seed":SEED,
            "backend":"AerSimulator(method=statevector), ideal, no noise", "circuit_count":len(results)}
    (out/"results.json").write_text(json.dumps({"meta":meta,"results":results,"series":series},ensure_ascii=False,indent=2),encoding="utf-8")
    with (out/"measurements.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f); w.writerow(["circuit","outcome","shots","count","probability","frequency","seed"])
        for key,r in results.items():
            for k in sorted(r["probabilities"]):
                w.writerow([key,k,r["shots"],r["counts"].get(k,0),r["probabilities"][k],r["counts"].get(k,0)/r["shots"],r["seed"]])

    groups = {
        "prep":["e1_2","e1_3"], "f17":["f17a","f17b"], "f18":["f18a","f18b"],
        "f19":["f19a","f19b","f19c","f19d","f19e","f19f"],
        "phase":["e2_1","e2_2a","e2_2b","e2_3"],
        "positive":["e2_4raw","e2_4","e2_5","e2_6"],
        "negative":["e2_7raw","e2_7","e2_8","e2_9"],
        "rotation":["e2_10"],
        "hh":["e2_11","e2_12","e2_11real","e2_12real"],
        "f22":["f22a","f22b","f22c"], "f23":["f23a","f23b"],
    }
    for name, keys in groups.items():
        cols = 1 if name == "rotation" else (3 if name in ["f19", "f22"] else 2)
        rows = (len(keys)+cols-1)//cols
        parts=[]
        for key in keys:
            qc,label,_ = all_circuits[key]
            fig=qc.draw(output="mpl",fold=-1,style="iqp",scale=.85,idle_wires=True)
            buf=BytesIO();fig.savefig(buf,dpi=220,bbox_inches="tight",facecolor="white");plt.close(fig)
            buf.seek(0);im=Image.open(buf).convert("RGB")
            bounds=ImageChops.difference(im,Image.new("RGB",im.size,"white")).getbbox()
            parts.append((im.crop(bounds),label))
        cw=max(im.width for im,_ in parts)+50
        ch=max(im.height for im,_ in parts)+65
        sheet=Image.new("RGB",(cw*cols,ch*rows),"white")
        draw=ImageDraw.Draw(sheet);font=ImageFont.truetype(findfont("DejaVu Sans"),25)
        for i,(im,label) in enumerate(parts):
            x=(i%cols)*cw;y=(i//cols)*ch
            draw.text((x+15,y+5),label,font=font,fill="black")
            sheet.paste(im,(x+15,y+48))
        sheet.save(figs/f"{name}.png")

    fig,ax=plt.subplots(figsize=(8,3))
    ax.plot([x["N"] for x in series],[100*x["f1"] for x in series],"o-",label="Частота |1⟩",color="#1f77b4")
    ax.axhline(50,color="#d77918",ls="--",label="Теория 50 %")
    ax.set(xscale="log",xlabel="Число измерений N",ylabel="Частота, %",ylim=(-5,105))
    ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(figs/"convergence.png",dpi=220);plt.close(fig)
    fig=plt.figure(figsize=(10,5.4))
    u=np.linspace(0,2*np.pi,40); v=np.linspace(0,np.pi,20)
    for i,key in enumerate(["f19a","f19b","f19c","f19d","f19e","f19f"]):
        ax=fig.add_subplot(2,3,i+1,projection="3d")
        ax.plot_wireframe(np.outer(np.cos(u),np.sin(v)),np.outer(np.sin(u),np.sin(v)),np.outer(np.ones_like(u),np.cos(v)),rstride=5,cstride=4,color="#bac4ce",alpha=.35,linewidth=.5)
        x,y,z=results[key]["bloch"]
        ax.quiver(0,0,0,x,y,z,color="#1f77b4",linewidth=2,arrow_length_ratio=.18)
        for coord in [(1.2,0,0,"x"),(0,1.2,0,"y"),(0,0,1.2,"z")]: ax.text(*coord)
        ax.set(xlim=(-1.2,1.2),ylim=(-1.2,1.2),zlim=(-1.2,1.2),title=results[key]["label"])
        ax.set_box_aspect((1,1,1));ax.view_init(22,35);ax.set_axis_off()
    fig.tight_layout();fig.savefig(figs/"bloch.png",dpi=220,bbox_inches="tight");plt.close(fig)
    print(json.dumps(meta,ensure_ascii=False))
    print("Self-checks passed: states, counts, probabilities, phase corrections and QASM round trips.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("results"))
    main(parser.parse_args().out)
