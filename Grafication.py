import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

# ---------------------------
# 1. Cargar pesos de obstáculos (L2R)
# ---------------------------
nodes_l2r = pd.read_csv("/mnt/data/node_scores_unified_L2R.csv")

# Nos quedamos solo con columnas clave de obstáculos
obstacles = nodes_l2r["node_id"].tolist()

# ---------------------------
# 2. Definir estructura secuencial: segmentos + start/finish + tasks
# ---------------------------
# Segmentos entre obstáculos
segments = [f"S{i}" for i in range(0, len(obstacles) + 1)]  # S0..S10 si hay 10 obstáculos
start_node = "Start"
finish_node = "Finish"

# Mapear Start ~ S0, y S10 -> Finish al final
# Tasks: 5 tasks colgadas de ciertos segmentos (aproximación)
tasks_info = {
    "T1": {"attach_segment": "S2", "points": 6},
    "T2": {"attach_segment": "S4", "points": 6},
    "T3": {"attach_segment": "S6", "points": 10},
    "T4": {"attach_segment": "S8", "points": 14},
    "T5": {"attach_segment": "S10", "points": 16},
}

# ---------------------------
# 3. Construir tabla de nodos para el nuevo grafo
# ---------------------------
node_rows = []

# Obstáculos: traemos pesos y estadísticas desde L2R
for _, row in nodes_l2r.iterrows():
    node_rows.append({
        "node_id": row["node_id"],
        "type": "obstacle",
        "prize": row["node_weight_final_L2R"],  # prize ya normalizado [0,1]
        "points_expected": row["node_points_expected"],
        "time_expected": row["node_time_expected"],
        "energy_expected": row["node_energy_expected"],
        "risk": row["risk"]
    })

# Segmentos (incluyendo start-segment y last-segment)
for s in segments:
    node_rows.append({
        "node_id": s,
        "type": "segment",
        "prize": 0.0,
        "points_expected": 0.0,
        "time_expected": 0.0,
        "energy_expected": 0.0,
        "risk": 0.0
    })

# Start y Finish como nodos explícitos
node_rows.append({
    "node_id": start_node,
    "type": "start",
    "prize": 0.0,
    "points_expected": 0.0,
    "time_expected": 0.0,
    "energy_expected": 0.0,
    "risk": 0.0
})
node_rows.append({
    "node_id": finish_node,
    "type": "finish",
    "prize": 0.0,
    "points_expected": 0.0,
    "time_expected": 0.0,
    "energy_expected": 0.0,
    "risk": 0.0
})

# Tasks: prize normalizado basado en puntos máximos (máx 16)
MAX_TASK_POINTS = 16.0
for t_id, info in tasks_info.items():
    node_rows.append({
        "node_id": t_id,
        "type": "task",
        "prize": info["points"] / MAX_TASK_POINTS,  # normalizar 0-1
        "points_expected": info["points"],
        "time_expected": 20.0,   # tiempo aproximado en segundos (configurable)
        "energy_expected": 3.0,  # energía aproximada (configurable)
        "risk": 0.3              # riesgo moderado (configurable)
    })

nodes_seq = pd.DataFrame(node_rows)

# ---------------------------
# 4. Construir tabla de aristas secuenciales
# ---------------------------
ALPHA = 1.0
BETA = 0.8
DELTA = 3.0  # peso del riesgo en el costo

edge_rows = []

# helpers
def edge_cost(time, energy, risk):
    return ALPHA * time + BETA * energy + DELTA * risk

# 4.1. Start -> S0
time_s0 = 5.0
energy_s0 = 1.0
edge_rows.append({
    "from": start_node,
    "to": "S0",
    "kind": "start_to_segment",
    "travel_time": time_s0,
    "travel_energy": energy_s0,
    "risk_edge": 0.0,
    "edge_cost": edge_cost(time_s0, energy_s0, 0.0)
})

# 4.2. Para cada obstáculo i (1..N):
#      S(i-1) -> Oi (hacer obstáculo) -> S(i)
#      S(i-1) -> S(i) (bypass)
for i, o in enumerate(obstacles, start=1):
    prev_seg = f"S{i-1}"
    next_seg = f"S{i}"

    # Costos de segmento (aproximados, puedes ajustar)
    travel_time_seg = 10.0
    travel_energy_seg = 2.0

    # Riesgo del obstáculo desde L2R
    risk_o = float(nodes_l2r.loc[nodes_l2r["node_id"] == o, "risk"].values[0])

    # S(i-1) -> Oi (entrar a obstáculo)
    edge_rows.append({
        "from": prev_seg,
        "to": o,
        "kind": "take_obstacle",
        "travel_time": travel_time_seg,
        "travel_energy": travel_energy_seg,
        "risk_edge": risk_o,
        "edge_cost": edge_cost(travel_time_seg, travel_energy_seg, risk_o)
    })

    # Oi -> S(i) (salir, sin costo adicional grande - ya contamos el nodo)
    edge_rows.append({
        "from": o,
        "to": next_seg,
        "kind": "exit_obstacle",
        "travel_time": 0.0,
        "travel_energy": 0.0,
        "risk_edge": 0.0,
        "edge_cost": edge_cost(0.0, 0.0, 0.0)
    })

    # Bypass: S(i-1) -> S(i)
    bypass_time = 6.0   # más corto que hacer obstáculo
    bypass_energy = 1.2
    risk_bypass = 0.1   # riesgo bajo
    edge_rows.append({
        "from": prev_seg,
        "to": next_seg,
        "kind": "bypass_obstacle",
        "travel_time": bypass_time,
        "travel_energy": bypass_energy,
        "risk_edge": risk_bypass,
        "edge_cost": edge_cost(bypass_time, bypass_energy, risk_bypass)
    })

# 4.3. Último segmento -> Finish
time_last = 5.0
energy_last = 1.0
edge_rows.append({
    "from": segments[-1],  # S10
    "to": finish_node,
    "kind": "segment_to_finish",
    "travel_time": time_last,
    "travel_energy": energy_last,
    "risk_edge": 0.0,
    "edge_cost": edge_cost(time_last, energy_last, 0.0)
})

# 4.4. Tasks: Sk -> Tj -> Sk
for t_id, info in tasks_info.items():
    seg = info["attach_segment"]
    # buscamos el nodo de la task
    t_time = float(nodes_seq.loc[nodes_seq["node_id"] == t_id, "time_expected"].values[0])
    t_energy = float(nodes_seq.loc[nodes_seq["node_id"] == t_id, "energy_expected"].values[0])
    t_risk = float(nodes_seq.loc[nodes_seq["node_id"] == t_id, "risk"].values[0])

    # Ir a la task
    edge_rows.append({
        "from": seg,
        "to": t_id,
        "kind": "go_task",
        "travel_time": t_time / 2.0,
        "travel_energy": t_energy / 2.0,
        "risk_edge": t_risk,
        "edge_cost": edge_cost(t_time / 2.0, t_energy / 2.0, t_risk)
    })
    # Volver desde la task
    edge_rows.append({
        "from": t_id,
        "to": seg,
        "kind": "return_task",
        "travel_time": t_time / 2.0,
        "travel_energy": t_energy / 2.0,
        "risk_edge": t_risk,
        "edge_cost": edge_cost(t_time / 2.0, t_energy / 2.0, t_risk)
    })

edges_seq = pd.DataFrame(edge_rows)

# ---------------------------
# 5. Exportar nuevos CSVs
# ---------------------------
nodes_seq_path = "/mnt/data/sequential_nodes_L2R.csv"
edges_seq_path = "/mnt/data/sequential_edges_L2R.csv"
nodes_seq.to_csv(nodes_seq_path, index=False)
edges_seq.to_csv(edges_seq_path, index=False)

# ---------------------------
# 6. Dibujar el grafo secuencial
# ---------------------------
G = nx.DiGraph()

# Añadir nodos
for _, r in nodes_seq.iterrows():
    G.add_node(r["node_id"], type=r["type"], prize=r["prize"])

# Añadir aristas
for _, r in edges_seq.iterrows():
    G.add_edge(r["from"], r["to"], kind=r["kind"], cost=r["edge_cost"])

# Layout intentando parecerse a un campo lineal con ramas de tasks
pos = {}

# Start, Finish, segmentos en línea horizontal
pos[start_node] = (-1, 0)
for i, s in enumerate(segments):
    pos[s] = (i, 0)
pos[finish_node] = (len(segments), 0)

# Obstáculos un poco arriba
for i, o in enumerate(obstacles, start=1):
    pos[o] = (i - 0.2, 1.0)

# Tasks como ramas hacia abajo o arriba
task_offsets = {"T1": 1.5, "T2": -1.5, "T3": 1.8, "T4": -1.8, "T5": 2.0}
for t_id, info in tasks_info.items():
    sx, sy = pos[info["attach_segment"]]
    pos[t_id] = (sx + 0.3, task_offsets[t_id])

plt.figure(figsize=(16, 7))

# Colores por tipo
color_map = []
for n in G.nodes():
    t = G.nodes[n]["type"]
    if t == "start":
        color_map.append("lightgreen")
    elif t == "finish":
        color_map.append("lightcoral")
    elif t == "segment":
        color_map.append("lightgray")
    elif t == "obstacle":
        color_map.append("gold")
    elif t == "task":
        color_map.append("deepskyblue")
    else:
        color_map.append("white")

nx.draw_networkx_nodes(G, pos, node_color=color_map, node_size=800, edgecolors="black")
nx.draw_networkx_labels(G, pos, font_size=8)

# Dibujar todas las aristas
nx.draw_networkx_edges(G, pos, arrows=True, width=1.0, alpha=0.7)

plt.title("Grafo secuencial NASA HERC 2024\n(Obstáculos como decisiones forward-only + tasks laterales)")
plt.axis("off")
plt.show()

(nodes_seq_path, edges_seq_path)
