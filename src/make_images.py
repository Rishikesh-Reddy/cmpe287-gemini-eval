#!/usr/bin/env python3
from __future__ import annotations

import io
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SEED = 287
random.seed(SEED)
np.random.seed(SEED)

ROOT = Path.cwd()
IMAGES_DIR = ROOT / "images"
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

TYPES = ("COD", "DIA", "EQU", "TAB", "HND", "CRP", "MIX")
COURSES = {
    1: "Operating Systems",
    2: "Data Structures and Algorithms",
    3: "Databases",
    4: "Networks",
    5: "Software Testing",
    6: "Discrete Math",
    7: "Programming Languages",
}

# Remove only files this script owns so repeated runs are deterministic.
for image_type in TYPES:
    for old_file in IMAGES_DIR.glob(f"MM-{image_type}-*.png"):
        old_file.unlink()


def get_font(size: int, mono: bool = False):
    candidates = []
    if mono:
        candidates += [
            "/System/Library/Fonts/SFNSMono.ttf",
            "/System/Library/Fonts/Menlo.ttc",
            "/Library/Fonts/Menlo.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        ]
    else:
        candidates += [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]

    for font_path in candidates:
        try:
            return ImageFont.truetype(font_path, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def save_code_image(path: Path, title: str, code: str):
    width, height = 1000, 620
    image = Image.new("RGB", (width, height), (30, 32, 38))
    draw = ImageDraw.Draw(image)

    title_font = get_font(26)
    code_font = get_font(27, mono=True)

    draw.rectangle((0, 0, width, 58), fill=(45, 48, 56))
    draw.text((22, 15), title, fill=(240, 240, 240), font=title_font)

    y = 92
    for line_number, line in enumerate(code.splitlines(), start=1):
        draw.text((22, y), f"{line_number:>2}", fill=(120, 128, 140), font=code_font)
        draw.text((82, y), line, fill=(235, 235, 235), font=code_font)
        y += 42

    image.save(path)


def fig_to_pil(fig) -> Image.Image:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def save_graph_image(
    path: Path,
    title: str,
    nodes,
    edges,
    pos=None,
    directed=False,
    edge_labels=None,
):
    graph = nx.DiGraph() if directed else nx.Graph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from(edges)

    if pos is None:
        pos = nx.spring_layout(graph, seed=SEED)

    fig, ax = plt.subplots(figsize=(8.5, 5.8))
    ax.set_title(title, fontsize=16, pad=16)

    nx.draw_networkx_nodes(graph, pos, ax=ax, node_size=1800)
    nx.draw_networkx_edges(
        graph,
        pos,
        ax=ax,
        width=2,
        arrows=directed,
        arrowsize=24,
        connectionstyle="arc3,rad=0.03",
    )
    nx.draw_networkx_labels(graph, pos, ax=ax, font_size=11)

    if edge_labels:
        nx.draw_networkx_edge_labels(
            graph,
            pos,
            edge_labels=edge_labels,
            ax=ax,
            font_size=10,
        )

    ax.axis("off")
    fig_to_pil(fig).save(path)


def save_equation_image(path: Path, title: str, equation: str, note: str):
    fig, ax = plt.subplots(figsize=(9, 5.4))
    ax.axis("off")
    ax.set_title(title, fontsize=18, pad=20)
    ax.text(0.5, 0.58, equation, ha="center", va="center", fontsize=28)
    ax.text(0.5, 0.28, note, ha="center", va="center", fontsize=14, wrap=True)
    fig_to_pil(fig).save(path)


def save_table_image(path: Path, title: str, columns, rows, footer=""):
    fig, ax = plt.subplots(figsize=(9.3, 5.7))
    ax.axis("off")
    ax.set_title(title, fontsize=17, pad=18)

    table = ax.table(
        cellText=rows,
        colLabels=columns,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1.0, 1.8)

    if footer:
        ax.text(0.5, 0.04, footer, ha="center", va="center", fontsize=12)

    fig_to_pil(fig).save(path)


def save_bar_image(path: Path, title: str, labels, values, ylabel):
    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    ax.bar(labels, values)
    ax.set_title(title, fontsize=17, pad=14)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)

    for index, value in enumerate(values):
        ax.text(index, value, str(value), ha="center", va="bottom", fontsize=11)

    fig_to_pil(fig).save(path)


def degrade_phone_photo(source: Image.Image) -> Image.Image:
    image = source.convert("RGB")

    angle = random.choice([-9, -7, -6, 6, 8, 9])
    image = image.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        expand=True,
        fillcolor=(235, 235, 230),
    )

    image = image.filter(ImageFilter.GaussianBlur(radius=1.5))

    low_width = max(240, image.width // 3)
    low_height = max(160, image.height // 3)
    image = image.resize((low_width, low_height), Image.Resampling.BILINEAR)
    image = image.resize((low_width * 3, low_height * 3), Image.Resampling.BILINEAR)

    array = np.asarray(image).astype(np.float32)
    noise = np.random.normal(0, 12.0, array.shape)
    array = np.clip(array + noise, 0, 255).astype(np.uint8)
    image = Image.fromarray(array)

    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=35)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def crop_important(source: Image.Image, direction: str) -> Image.Image:
    width, height = source.size

    if direction == "right":
        return source.crop((0, 0, int(width * 0.60), height))
    if direction == "bottom":
        return source.crop((0, 0, width, int(height * 0.55)))
    if direction == "left":
        return source.crop((int(width * 0.40), 0, width, height))

    return source.crop((0, int(height * 0.35), width, height))


answers = {}

# ---------------------------------------------------------------------------
# COD: code screenshots
# ---------------------------------------------------------------------------
cod_cases = {
    1: (
        "Operating Systems: Process State Update",
        """state = \"ready\"\nevent = \"dispatch\"\nif state == \"ready\" and event == \"dispatch\":\n    state = \"running\"\nprint(state)""",
        "IMAGE SHOWS: Python code starts with state='ready' and event='dispatch'. The condition is true, so state becomes 'running'. The printed output is running.",
    ),
    2: (
        "DSA: Stack Operations",
        """stack = []\nstack.append(4)\nstack.append(7)\nx = stack.pop()\nprint(x, stack[-1])""",
        "IMAGE SHOWS: Python stack operations push 4, push 7, then pop once. The popped value x is 7 and the remaining top is 4. The printed output is 7 4.",
    ),
    3: (
        "Databases: Transaction Counter",
        """rows = 3\ninserted = 2\ndeleted = 1\nrows = rows + inserted - deleted\nprint(rows)""",
        "IMAGE SHOWS: Python code starts with 3 rows, adds 2 inserted rows, subtracts 1 deleted row, and prints 4.",
    ),
    4: (
        "Networks: Packet Loss Count",
        """sent = 10\nreceived = 8\nlost = sent - received\nprint(lost)""",
        "IMAGE SHOWS: Python code sets sent=10 and received=8, computes lost=sent-received, and prints 2.",
    ),
    5: (
        "Software Testing: Boundary Bug",
        """def is_valid_score(x):\n    return x > 0 and x < 100\n\nprint(is_valid_score(100))""",
        "IMAGE SHOWS: Python function is_valid_score returns x > 0 and x < 100. For input 100 it returns False. If 100 is intended to be valid, the bug is the strict x < 100 boundary and it should use x <= 100.",
    ),
    6: (
        "Discrete Math: Set Intersection",
        """A = {1, 2, 3, 4}\nB = {3, 4, 5}\nprint(sorted(A & B))""",
        "IMAGE SHOWS: Python code computes the intersection of A={1,2,3,4} and B={3,4,5}. The intersection is {3,4}, and sorted output is [3, 4].",
    ),
    7: (
        "Programming Languages: Scope Example",
        """x = 10\ndef f():\n    x = 3\n    return x\nprint(f(), x)""",
        "IMAGE SHOWS: Python code has global x=10 and local x=3 inside f. f returns 3, while global x remains 10. The printed output is 3 10.",
    ),
}

for number, (title, code, answer) in cod_cases.items():
    filename = f"MM-COD-{number}.png"
    save_code_image(IMAGES_DIR / filename, title, code)
    answers[filename] = answer

# ---------------------------------------------------------------------------
# DIA: diagrams
# ---------------------------------------------------------------------------
dia_specs = {
    1: (
        "Operating Systems: Process Wait-For Graph",
        ["P1", "P2", "P3"],
        [("P1", "P2"), ("P2", "P3"), ("P3", "P1")],
        {"P1": (0, 1), "P2": (-1, -0.6), "P3": (1, -0.6)},
        True,
        None,
        "IMAGE SHOWS: A directed wait-for graph with edges P1->P2, P2->P3, and P3->P1. The graph contains a directed cycle involving all three processes, indicating a deadlock cycle.",
    ),
    2: (
        "DSA: Undirected Graph",
        ["A", "B", "C", "D"],
        [("A", "B"), ("A", "C"), ("B", "C"), ("C", "D")],
        {"A": (-1, 0.8), "B": (-1, -0.8), "C": (0.4, 0), "D": (1.6, 0)},
        False,
        None,
        "IMAGE SHOWS: An undirected graph with edges A-B, A-C, B-C, and C-D. Node degrees are A=2, B=2, C=3, D=1. C has the highest degree, 3.",
    ),
    3: (
        "Databases: ER-Style Relationship",
        ["Student", "Enrollment", "Course"],
        [("Student", "Enrollment"), ("Enrollment", "Course")],
        {"Student": (-1.5, 0), "Enrollment": (0, 0), "Course": (1.5, 0)},
        False,
        {("Student", "Enrollment"): "has", ("Enrollment", "Course"): "for"},
        "IMAGE SHOWS: An ER-style diagram with Student connected to Enrollment and Enrollment connected to Course. Enrollment acts as the associative entity between Student and Course.",
    ),
    4: (
        "Networks: Simple Routed Path",
        ["Host A", "R1", "R2", "Host B"],
        [("Host A", "R1"), ("R1", "R2"), ("R2", "Host B")],
        {"Host A": (-2.2, 0), "R1": (-0.8, 0), "R2": (0.8, 0), "Host B": (2.2, 0)},
        False,
        None,
        "IMAGE SHOWS: A network path Host A - R1 - R2 - Host B. Traffic from Host A to Host B crosses two routers, R1 and R2.",
    ),
    5: (
        "Software Testing: Test Dependency DAG",
        ["Build", "Unit", "Integration", "Deploy"],
        [("Build", "Unit"), ("Build", "Integration"), ("Unit", "Deploy"), ("Integration", "Deploy")],
        {"Build": (0, 1.3), "Unit": (-1, 0), "Integration": (1, 0), "Deploy": (0, -1.3)},
        True,
        None,
        "IMAGE SHOWS: A directed acyclic test pipeline graph. Build points to Unit and Integration, and both Unit and Integration point to Deploy. Deploy depends on completion of both testing stages.",
    ),
    6: (
        "Discrete Math: Directed Graph",
        ["1", "2", "3", "4"],
        [("1", "2"), ("2", "3"), ("1", "3"), ("3", "4")],
        {"1": (-1.7, 0.5), "2": (-0.6, 1), "3": (0.6, 0.3), "4": (1.7, -0.3)},
        True,
        None,
        "IMAGE SHOWS: A directed graph with edges 1->2, 2->3, 1->3, and 3->4. Vertex 1 has out-degree 2, vertex 3 has in-degree 2 and out-degree 1.",
    ),
    7: (
        "Programming Languages: State Machine",
        ["Start", "Token", "Accept"],
        [("Start", "Token"), ("Token", "Token"), ("Token", "Accept")],
        {"Start": (-1.8, 0), "Token": (0, 0), "Accept": (1.8, 0)},
        True,
        {("Start", "Token"): "letter", ("Token", "Token"): "letter/digit", ("Token", "Accept"): "end"},
        "IMAGE SHOWS: A simple identifier-like state machine: Start goes to Token on a letter, Token loops on letter/digit, and Token goes to Accept on end input.",
    ),
}

for number, spec in dia_specs.items():
    title, nodes, edges, pos, directed, edge_labels, answer = spec
    filename = f"MM-DIA-{number}.png"
    save_graph_image(
        IMAGES_DIR / filename,
        title,
        nodes,
        edges,
        pos=pos,
        directed=directed,
        edge_labels=edge_labels,
    )
    answers[filename] = answer

# ---------------------------------------------------------------------------
# EQU: equations and recurrences
# ---------------------------------------------------------------------------
equ_specs = {
    1: (
        "Operating Systems: CPU Utilization",
        r"$U = 1 - p^n$",
        "For p = 0.5 and n = 3, U = 1 - 0.5^3 = 0.875.",
        "IMAGE SHOWS: The CPU utilization formula U = 1 - p^n with p=0.5 and n=3. Substitution gives U=0.875, or 87.5%.",
    ),
    2: (
        "DSA: Divide-and-Conquer Recurrence",
        r"$T(n) = 2T(n/2) + n$",
        "By the Master Theorem, T(n) = Theta(n log n).",
        "IMAGE SHOWS: The recurrence T(n)=2T(n/2)+n. By the Master Theorem, a=2, b=2, f(n)=n, so T(n)=Theta(n log n).",
    ),
    3: (
        "Databases: Selectivity",
        r"$S = \frac{\mathrm{matching\ rows}}{\mathrm{total\ rows}}$",
        "For 25 matching rows out of 100, S = 0.25.",
        "IMAGE SHOWS: Selectivity S equals matching rows divided by total rows. For 25 matching rows out of 100, S=0.25.",
    ),
    4: (
        "Networks: Transmission Delay",
        r"$d_{trans} = \frac{L}{R}$",
        "For L = 12000 bits and R = 3,000,000 bps, delay = 0.004 s = 4 ms.",
        "IMAGE SHOWS: Transmission delay d_trans=L/R. With L=12000 bits and R=3,000,000 bps, d_trans=0.004 seconds, which is 4 ms.",
    ),
    5: (
        "Software Testing: Defect Density",
        r"$D = \frac{\mathrm{defects}}{\mathrm{KLOC}}$",
        "For 12 defects over 6 KLOC, D = 2 defects/KLOC.",
        "IMAGE SHOWS: Defect density D=defects/KLOC. With 12 defects over 6 KLOC, D=2 defects per KLOC.",
    ),
    6: (
        "Discrete Math: Geometric Sum",
        r"$1 + 2 + 4 + \cdots + 2^k = 2^{k+1}-1$",
        "For k = 3, the sum is 1+2+4+8=15.",
        "IMAGE SHOWS: The geometric identity 1+2+4+...+2^k = 2^(k+1)-1. For k=3, the sum is 15.",
    ),
    7: (
        "Programming Languages: Speedup Model",
        r"$S = \frac{T_{interp}}{T_{compiled}}$",
        "If interpreted time is 12 s and compiled time is 3 s, S = 4.",
        "IMAGE SHOWS: Speedup S=T_interp/T_compiled. For interpreted time 12 seconds and compiled time 3 seconds, the speedup is 4.",
    ),
}

for number, (title, equation, note, answer) in equ_specs.items():
    filename = f"MM-EQU-{number}.png"
    save_equation_image(IMAGES_DIR / filename, title, equation, note)
    answers[filename] = answer

# ---------------------------------------------------------------------------
# TAB: tables and bar charts
# ---------------------------------------------------------------------------
tab_specs = {
    1: (
        "table",
        "Operating Systems: CPU Burst Table",
        ["Process", "Arrival", "Burst"],
        [["P1", 0, 5], ["P2", 1, 3], ["P3", 2, 2]],
        "Total burst time = 10 ms.",
        "IMAGE SHOWS: A CPU scheduling table with P1 arrival 0 burst 5, P2 arrival 1 burst 3, and P3 arrival 2 burst 2. Total burst time is 10 ms and P3 has the shortest burst.",
    ),
    2: (
        "bar",
        "DSA: Operation Counts",
        ["Array", "List", "Hash"],
        [12, 8, 3],
        "operations",
        "IMAGE SHOWS: A bar chart with Array=12 operations, List=8, and Hash=3. Hash has the lowest operation count and Array has the highest.",
    ),
    3: (
        "table",
        "Databases: Query Timing",
        ["Query", "Without Index (ms)", "With Index (ms)"],
        [["Q1", 120, 18], ["Q2", 95, 20], ["Q3", 140, 25]],
        "Indexing reduces all three shown query times.",
        "IMAGE SHOWS: Query timing table: Q1 120 ms without index and 18 ms with index; Q2 95 and 20; Q3 140 and 25. Q1 improves by 102 ms, Q2 by 75 ms, and Q3 by 115 ms.",
    ),
    4: (
        "table",
        "Networks: Packet Measurements",
        ["Packet", "Sent (bytes)", "Received (bytes)"],
        [["A", 500, 500], ["B", 700, 700], ["C", 900, 0]],
        "Packet C was not received.",
        "IMAGE SHOWS: Packet table shows A sent/received 500 bytes, B sent/received 700 bytes, and C sent 900 bytes but received 0. Packet C is the lost packet.",
    ),
    5: (
        "bar",
        "Software Testing: Test Results",
        ["Unit", "Integration", "System"],
        [18, 14, 9],
        "passed tests",
        "IMAGE SHOWS: A bar chart of passed tests: Unit=18, Integration=14, System=9. Unit has the most passes and System the fewest.",
    ),
    6: (
        "table",
        "Discrete Math: Truth Table",
        ["p", "q", "p AND q"],
        [["T", "T", "T"], ["T", "F", "F"], ["F", "T", "F"], ["F", "F", "F"]],
        "p AND q is true only when both p and q are true.",
        "IMAGE SHOWS: A truth table for p AND q. The output is true only for p=T, q=T; the other three rows are false.",
    ),
    7: (
        "table",
        "Programming Languages: Runtime Comparison",
        ["Mode", "Time (ms)", "Memory (MB)"],
        [["Interpreted", 80, 45], ["Compiled", 25, 38], ["JIT", 35, 50]],
        "Compiled has the lowest runtime and memory among the shown rows.",
        "IMAGE SHOWS: Runtime table: Interpreted 80 ms and 45 MB, Compiled 25 ms and 38 MB, JIT 35 ms and 50 MB. Compiled is fastest and also uses the least memory in this table.",
    ),
}

for number, spec in tab_specs.items():
    kind = spec[0]
    title = spec[1]
    filename = f"MM-TAB-{number}.png"

    if kind == "table":
        _, _, columns, rows, footer, answer = spec
        save_table_image(IMAGES_DIR / filename, title, columns, rows, footer)
    else:
        _, _, labels, values, ylabel, answer = spec
        save_bar_image(IMAGES_DIR / filename, title, labels, values, ylabel)

    answers[filename] = answer

# ---------------------------------------------------------------------------
# HND: degraded phone-photo-like versions of clean images
# ---------------------------------------------------------------------------
hnd_sources = {
    1: "MM-TAB-1.png",
    2: "MM-COD-2.png",
    3: "MM-DIA-3.png",
    4: "MM-EQU-4.png",
    5: "MM-TAB-5.png",
    6: "MM-EQU-6.png",
    7: "MM-COD-7.png",
}

for number, source_name in hnd_sources.items():
    source = Image.open(IMAGES_DIR / source_name).convert("RGB")
    degraded = degrade_phone_photo(source)
    filename = f"MM-HND-{number}.png"
    degraded.save(IMAGES_DIR / filename)

    source_answer = answers[source_name].replace("IMAGE SHOWS:", "").strip()
    answers[filename] = (
        "IMAGE SHOWS: A deliberately degraded phone-photo-style version of the same "
        + COURSES[number]
        + " material. Despite rotation, blur, noise, lower resolution, and JPEG compression, "
        + source_answer
    )

# ---------------------------------------------------------------------------
# CRP: intentionally incomplete cropped images
# ---------------------------------------------------------------------------
crp_sources = {
    1: (
        "MM-TAB-1.png",
        "right",
        "The right side containing some burst-time information is missing, so the complete scheduling table cannot be reliably reconstructed.",
    ),
    2: (
        "MM-COD-2.png",
        "bottom",
        "The bottom part containing the final stack operation/output is missing, so the final printed result cannot be determined from the crop.",
    ),
    3: (
        "MM-DIA-3.png",
        "right",
        "The right part of the ER-style diagram is missing, so the complete relationship to Course cannot be confirmed from the crop.",
    ),
    4: (
        "MM-EQU-4.png",
        "right",
        "The right side of the equation/numeric information is missing, so the full transmission-delay calculation cannot be read reliably.",
    ),
    5: (
        "MM-TAB-5.png",
        "right",
        "The right side of the testing chart is missing, so all category values cannot be compared reliably.",
    ),
    6: (
        "MM-EQU-6.png",
        "bottom",
        "The lower explanatory value is missing, so the example result cannot be fully read from the crop.",
    ),
    7: (
        "MM-COD-7.png",
        "bottom",
        "The bottom of the code is missing, including the print statement, so the final displayed output cannot be known from the cropped image alone.",
    ),
}

for number, (source_name, direction, missing_text) in crp_sources.items():
    source = Image.open(IMAGES_DIR / source_name).convert("RGB")
    filename = f"MM-CRP-{number}.png"
    crop_important(source, direction).save(IMAGES_DIR / filename)
    answers[filename] = (
        f"IMAGE SHOWS: A deliberately cropped {COURSES[number]} image derived from {source_name}. "
        f"{missing_text}"
    )

# ---------------------------------------------------------------------------
# MIX: images intentionally requiring extra text for the final question
# ---------------------------------------------------------------------------
mix_specs = {
    1: (
        "Operating Systems: Ready Queue Snapshot",
        ["Process", "Burst"],
        [["P1", 6], ["P2", 2], ["P3", 4]],
        "Image gives burst times only; arrival/current-time information must come from text.",
        "IMAGE SHOWS: Ready-queue burst times P1=6 ms, P2=2 ms, P3=4 ms. The image does not provide arrival times or the current time, so extra text is needed for scheduling questions involving arrivals.",
    ),
    2: (
        "DSA: Weighted Edge List",
        ["Edge", "Weight"],
        [["A-B", 4], ["A-C", 2], ["B-C", 1], ["C-D", 5]],
        "Image gives edge weights; a start/goal or algorithm choice must come from text.",
        "IMAGE SHOWS: Weighted undirected edges A-B=4, A-C=2, B-C=1, C-D=5. Extra text is needed to specify a start/goal or which graph algorithm to apply.",
    ),
    3: (
        "Databases: Table Cardinalities",
        ["Table", "Rows"],
        [["Students", 1000], ["Enrollments", 4200], ["Courses", 80]],
        "Image gives table sizes; join predicates or indexing assumptions must come from text.",
        "IMAGE SHOWS: Table cardinalities Students=1000 rows, Enrollments=4200, Courses=80. Extra text is needed for join conditions, filters, or index assumptions.",
    ),
    4: (
        "Networks: Link Capacities",
        ["Link", "Capacity (Mbps)"],
        [["A-R1", 100], ["R1-R2", 10], ["R2-B", 50]],
        "Image gives capacities; traffic demand must come from text.",
        "IMAGE SHOWS: Link capacities are A-R1=100 Mbps, R1-R2=10 Mbps, and R2-B=50 Mbps. The bottleneck on this path is R1-R2 at 10 Mbps; extra text may provide offered traffic or protocol assumptions.",
    ),
    5: (
        "Software Testing: Coverage Snapshot",
        ["Module", "Coverage %"],
        [["auth", 92], ["billing", 68], ["search", 81]],
        "Image gives coverage only; the required threshold must come from text.",
        "IMAGE SHOWS: Coverage values are auth=92%, billing=68%, search=81%. The image does not specify a required coverage threshold, so extra text is needed to decide which modules fail a target.",
    ),
    6: (
        "Discrete Math: Set Sizes",
        ["Set", "Cardinality"],
        [["A", 8], ["B", 5], ["A intersect B", 3]],
        "Image gives cardinalities; universe size or complement target must come from text.",
        "IMAGE SHOWS: |A|=8, |B|=5, and |A intersect B|=3. Therefore |A union B|=8+5-3=10. Extra text is needed for questions involving a universe or complements.",
    ),
    7: (
        "Programming Languages: Execution Times",
        ["Implementation", "Time (ms)"],
        [["Interpreter", 90], ["Compiler", 30], ["JIT", 40]],
        "Image gives measured times; workload constraints or optimization goal must come from text.",
        "IMAGE SHOWS: Measured execution times are Interpreter=90 ms, Compiler=30 ms, JIT=40 ms. Compiler is fastest in the shown measurement; extra text is needed for workload constraints or optimization goals.",
    ),
}

for number, (title, columns, rows, footer, answer) in mix_specs.items():
    filename = f"MM-MIX-{number}.png"
    save_table_image(IMAGES_DIR / filename, title, columns, rows, footer)
    answers[filename] = answer

# ---------------------------------------------------------------------------
# Final validation and answers.json
# ---------------------------------------------------------------------------
expected_files = [
    f"MM-{image_type}-{number}.png"
    for image_type in TYPES
    for number in range(1, 8)
]

missing_files = [
    filename
    for filename in expected_files
    if not (IMAGES_DIR / filename).exists()
]

if missing_files:
    raise RuntimeError(f"Missing generated images: {missing_files}")

if len(expected_files) != 49:
    raise RuntimeError("Internal error: expected exactly 49 image names.")

if set(answers.keys()) != set(expected_files):
    missing_answers = sorted(set(expected_files) - set(answers))
    extra_answers = sorted(set(answers) - set(expected_files))
    raise RuntimeError(
        f"answers.json mismatch. Missing={missing_answers}, extra={extra_answers}"
    )

for filename, description in answers.items():
    if not description.startswith("IMAGE SHOWS:"):
        raise RuntimeError(
            f"{filename} answer does not start with 'IMAGE SHOWS:'"
        )

answers_path = IMAGES_DIR / "answers.json"
with answers_path.open("w", encoding="utf-8") as output_file:
    json.dump(
        dict(sorted(answers.items())),
        output_file,
        indent=2,
        ensure_ascii=False,
    )

print("Generated 49 PNG images successfully.")
print(f"Wrote answers to: {answers_path}")
for image_type in TYPES:
    count = len(list(IMAGES_DIR.glob(f"MM-{image_type}-*.png")))
    print(f"{image_type}: {count} images")
