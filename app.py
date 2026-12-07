import math
import random
import json
import csv
import io
from http.server import HTTPServer, BaseHTTPRequestHandler

# ==========================================
# HMM ANOMALY DETECTOR
# Pure Python - No External Libraries
# ==========================================

random.seed(42)

STATES = 3
WINDOW_SIZE = 30
TRAIN_SIZE = 1800
TEST_SIZE = 1200

MEANS = [40, 60, 80]
STD = [2.5, 3.0, 2.5]

TRANSITIONS = [
    [0.94, 0.05, 0.01],
    [0.04, 0.92, 0.04],
    [0.01, 0.05, 0.94]
]


# ==========================================
# DATA GENERATION
# ==========================================

def generate_data(length):

    state = 0
    readings = []
    labels = []

    for _ in range(length):

        value = random.gauss(
            MEANS[state],
            STD[state]
        )

        readings.append(value)
        labels.append(0)

        probability = random.random()
        cumulative = 0

        for next_state in range(STATES):

            cumulative += TRANSITIONS[state][next_state]

            if probability <= cumulative:
                state = next_state
                break

    return readings, labels


# ==========================================
# GAUSSIAN HMM
# ==========================================

class GaussianHMM:

    def __init__(self, states=3):

        self.n = states

        self.pi = [1 / states] * states

        self.transition = [
            [0.94, 0.05, 0.01],
            [0.04, 0.92, 0.04],
            [0.01, 0.05, 0.94]
        ]

        self.means = [40, 60, 80]
        self.variances = [25, 25, 25]

    def gaussian(self, x, state):

        variance = max(self.variances[state], 0.01)

        exponent = -((x - self.means[state]) ** 2) / (
            2 * variance
        )

        return max(
            (1 / math.sqrt(2 * math.pi * variance))
            * math.exp(exponent),
            1e-300
        )

    def emission(self, x):

        return [
            self.gaussian(x, state)
            for state in range(self.n)
        ]

    # --------------------------------------
    # FORWARD ALGORITHM
    # --------------------------------------

    def forward(self, sequence):

        T = len(sequence)

        alpha = [
            [0.0] * self.n
            for _ in range(T)
        ]

        scales = [0.0] * T

        for i in range(self.n):

            alpha[0][i] = (
                self.pi[i] *
                self.gaussian(sequence[0], i)
            )

        scales[0] = max(sum(alpha[0]), 1e-300)

        alpha[0] = [
            x / scales[0]
            for x in alpha[0]
        ]

        for t in range(1, T):

            emission = self.emission(sequence[t])

            for j in range(self.n):

                total = sum(
                    alpha[t - 1][i] *
                    self.transition[i][j]
                    for i in range(self.n)
                )

                alpha[t][j] = total * emission[j]

            scales[t] = max(sum(alpha[t]), 1e-300)

            alpha[t] = [
                x / scales[t]
                for x in alpha[t]
            ]

        log_likelihood = sum(
            math.log(x)
            for x in scales
        )

        return alpha, scales, log_likelihood

    # --------------------------------------
    # BAUM-WELCH TRAINING
    # --------------------------------------

    def train(self, sequence, iterations=12):

        T = len(sequence)

        for iteration in range(iterations):

            alpha, scales, _ = self.forward(sequence)

            beta = [
                [0.0] * self.n
                for _ in range(T)
            ]

            for i in range(self.n):
                beta[T - 1][i] = 1.0

            for t in range(T - 2, -1, -1):

                for i in range(self.n):

                    total = 0

                    for j in range(self.n):

                        total += (
                            self.transition[i][j]
                            * self.gaussian(sequence[t + 1], j)
                            * beta[t + 1][j]
                        )

                    beta[t][i] = (
                        total / max(scales[t + 1], 1e-300)
                    )

            gamma = [
                [0.0] * self.n
                for _ in range(T)
            ]

            for t in range(T):

                denominator = sum(
                    alpha[t][i] * beta[t][i]
                    for i in range(self.n)
                )

                for i in range(self.n):

                    gamma[t][i] = (
                        alpha[t][i] * beta[t][i]
                        / max(denominator, 1e-300)
                    )

            # Update initial probabilities

            self.pi = gamma[0][:]

            # Update transition probabilities

            for i in range(self.n):

                denominator = sum(
                    gamma[t][i]
                    for t in range(T - 1)
                )

                for j in range(self.n):

                    numerator = 0

                    for t in range(T - 1):

                        numerator += (
                            alpha[t][i]
                            * self.transition[i][j]
                            * self.gaussian(sequence[t + 1], j)
                            * beta[t + 1][j]
                            / max(scales[t + 1], 1e-300)
                        )

                    self.transition[i][j] = (
                        numerator / max(denominator, 1e-300)
                    )

            # Update Gaussian means and variances

            for i in range(self.n):

                weight = sum(
                    gamma[t][i]
                    for t in range(T)
                )

                if weight > 0:

                    self.means[i] = sum(
                        gamma[t][i] * sequence[t]
                        for t in range(T)
                    ) / weight

                    self.variances[i] = max(
                        sum(
                            gamma[t][i]
                            * (sequence[t] - self.means[i]) ** 2
                            for t in range(T)
                        ) / weight,
                        1.0
                    )

            # Keep states ordered by their means

            order = sorted(
                range(self.n),
                key=lambda i: self.means[i]
            )

            self.means = [
                self.means[i] for i in order
            ]

            self.variances = [
                self.variances[i] for i in order
            ]

            self.pi = [
                self.pi[i] for i in order
            ]

            self.transition = [
                [
                    self.transition[i][j]
                    for j in order
                ]
                for i in order
            ]

        return self

    # --------------------------------------
    # WINDOW LOG-LIKELIHOOD
    # --------------------------------------

    def score(self, sequence):

        _, _, likelihood = self.forward(sequence)

        return likelihood / len(sequence)


# ==========================================
# TRAIN MODEL
# ==========================================

print("Generating normal sensor data...")

training_data, _ = generate_data(TRAIN_SIZE)

print("Training Gaussian HMM...")

model = GaussianHMM(STATES)
model.train(training_data)

print("Model training completed.")

print("Learned state means:", [
    round(x, 2) for x in model.means
])


# ==========================================
# TRAINING THRESHOLD
# ==========================================

training_scores = []

for i in range(
    0,
    len(training_data) - WINDOW_SIZE + 1,
    5
):

    window = training_data[i:i + WINDOW_SIZE]

    training_scores.append(
        model.score(window)
    )

training_scores.sort()

threshold_index = int(
    len(training_scores) * 0.01
)

threshold = training_scores[threshold_index]

print("Anomaly threshold:", round(threshold, 4))


# ==========================================
# TEST DATA
# ==========================================

print("Generating test sensor stream...")

test_data, actual_labels = generate_data(TEST_SIZE)

anomaly_ranges = [
    (200, 260),
    (500, 560),
    (850, 920),
    (1050, 1100)
]

for start, end in anomaly_ranges:

    for i in range(start, end):

        test_data[i] = random.gauss(115, 5)
        actual_labels[i] = 1


# ==========================================
# SLIDING WINDOW DETECTION
# ==========================================

predicted_labels = [0] * TEST_SIZE
likelihoods = [0.0] * TEST_SIZE

print("Detecting anomalies...")

for i in range(TEST_SIZE - WINDOW_SIZE + 1):

    window = test_data[i:i + WINDOW_SIZE]

    score = model.score(window)

    for j in range(i, i + WINDOW_SIZE):

        likelihoods[j] = score

        if score < threshold:

            predicted_labels[j] = 1


# ==========================================
# PERFORMANCE METRICS
# ==========================================

TP = FP = TN = FN = 0

for actual, predicted in zip(
    actual_labels,
    predicted_labels
):

    if actual == 1 and predicted == 1:
        TP += 1

    elif actual == 0 and predicted == 1:
        FP += 1

    elif actual == 0 and predicted == 0:
        TN += 1

    else:
        FN += 1


accuracy = (
    (TP + TN) / TEST_SIZE
) * 100

precision = (
    TP / max(TP + FP, 1)
) * 100

recall = (
    TP / max(TP + FN, 1)
) * 100

f1 = (
    2 * precision * recall
    / max(precision + recall, 0.0001)
)

print("Detection completed.")


# ==========================================
# DASHBOARD HTML
# ==========================================

def create_dashboard():

    data_json = json.dumps({
        "readings": test_data,
        "actual": actual_labels,
        "predicted": predicted_labels
    })

    html = """
<!DOCTYPE html>
<html>
<head>
<title>HMM Anomaly Detector</title>

<style>

body {
    margin: 0;
    font-family: Arial, sans-serif;
    background: #101827;
    color: white;
}

header {
    background: #18263b;
    padding: 25px;
    text-align: center;
}

header h1 {
    color: #38bdf8;
}

.container {
    padding: 25px;
}

.cards {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 15px;
}

.card {
    background: #1e293b;
    padding: 20px;
    border-radius: 10px;
}

.card h2 {
    color: #38bdf8;
}

.section {
    background: #1e293b;
    margin-top: 22px;
    padding: 22px;
    border-radius: 10px;
}

canvas {
    width: 100%;
    height: 350px;
    background: #0f172a;
    border-radius: 8px;
}

button {
    background: #0284c7;
    color: white;
    border: none;
    padding: 12px 20px;
    border-radius: 6px;
    cursor: pointer;
    margin-top: 15px;
}

button:hover {
    background: #0369a1;
}

table {
    width: 100%;
    border-collapse: collapse;
}

td, th {
    padding: 12px;
    border-bottom: 1px solid #475569;
    text-align: left;
}

footer {
    text-align: center;
    padding: 20px;
    color: #94a3b8;
}

</style>
</head>

<body>

<header>

<h1>HMM Anomaly Detector</h1>

<p>Predictive Maintenance and Manufacturing Monitoring</p>

</header>

<div class="container">

<div class="cards">

<div class="card">
<h2>Gaussian HMM</h2>
<p>3 Hidden States</p>
</div>

<div class="card">
<h2>""" + str(round(threshold, 4)) + """</h2>
<p>Anomaly Threshold</p>
</div>

<div class="card">
<h2>""" + str(round(accuracy, 2)) + """%</h2>
<p>Detection Accuracy</p>
</div>

<div class="card">
<h2>""" + str(sum(predicted_labels)) + """</h2>
<p>Detected Anomalous Samples</p>
</div>

</div>

<div class="section">

<h2>Sensor Monitoring Visualization</h2>

<p>Red regions represent detected anomalies.</p>

<canvas id="chart" width="1200" height="350"></canvas>

</div>

<div class="section">

<h2>Model Performance</h2>

<table>

<tr><th>Metric</th><th>Value</th></tr>

<tr><td>Accuracy</td><td>""" + str(round(accuracy, 2)) + """%</td></tr>

<tr><td>Precision</td><td>""" + str(round(precision, 2)) + """%</td></tr>

<tr><td>Recall</td><td>""" + str(round(recall, 2)) + """%</td></tr>

<tr><td>F1 Score</td><td>""" + str(round(f1, 2)) + """%</td></tr>

<tr><td>True Positives</td><td>""" + str(TP) + """</td></tr>

<tr><td>False Positives</td><td>""" + str(FP) + """</td></tr>

<tr><td>True Negatives</td><td>""" + str(TN) + """</td></tr>

<tr><td>False Negatives</td><td>""" + str(FN) + """</td></tr>

</table>

</div>

<div class="section">

<h2>Model Selection</h2>

<p><b>Algorithm:</b> Gaussian Hidden Markov Model.</p>

<p><b>Hidden States:</b> Three states representing low, medium and high machine operating conditions.</p>

<p><b>Emission Model:</b> Gaussian probability distributions.</p>

<p><b>Training:</b> Baum-Welch Expectation-Maximization algorithm.</p>

<p><b>Detection:</b> Log-likelihood scoring with a sliding window.</p>

<p><b>Threshold:</b> First percentile of normal training window likelihood scores.</p>

<p>Three states are selected because the simulated manufacturing sensor data contains three normal operating regimes.</p>

</div>

<div class="section">

<h2>Detection Process</h2>

<ol>
<li>Generate normal manufacturing sensor data.</li>
<li>Train the Gaussian Hidden Markov Model.</li>
<li>Calculate normal training likelihood scores.</li>
<li>Determine the anomaly threshold.</li>
<li>Process test data using sliding windows.</li>
<li>Flag windows with low likelihood scores.</li>
<li>Visualize anomalies and evaluate performance.</li>
</ol>

<a href="/download">
<button>Download CSV Report</button>
</a>

</div>

</div>

<footer>
HMM Anomaly Detector | Python Project
</footer>

<script>

const data = """ + data_json + """;

const canvas = document.getElementById("chart");
const ctx = canvas.getContext("2d");

const readings = data.readings;
const predicted = data.predicted;

const minValue = Math.min(...readings) - 10;
const maxValue = Math.max(...readings) + 10;

const width = canvas.width;
const height = canvas.height;

function yPosition(value) {

    return height -
        ((value - minValue) / (maxValue - minValue))
        * height;

}

// Draw grid

ctx.strokeStyle = "#334155";
ctx.lineWidth = 1;

for (let i = 0; i <= 5; i++) {

    let y = i * height / 5;

    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
    ctx.stroke();

}

// Draw sensor readings

ctx.beginPath();

ctx.strokeStyle = "#38bdf8";
ctx.lineWidth = 1.5;

for (let i = 0; i < readings.length; i++) {

    let x = i * width / readings.length;
    let y = yPosition(readings[i]);

    if (i === 0) {
        ctx.moveTo(x, y);
    } else {
        ctx.lineTo(x, y);
    }

}

ctx.stroke();

// Highlight detected anomalies

for (let i = 0; i < predicted.length; i++) {

    if (predicted[i] === 1) {

        let x = i * width / predicted.length;

        ctx.fillStyle = "rgba(239, 68, 68, 0.25)";

        ctx.fillRect(
            x,
            0,
            Math.max(width / predicted.length, 1),
            height
        );

    }

}

// Redraw sensor line over anomaly regions

ctx.beginPath();

ctx.strokeStyle = "#38bdf8";
ctx.lineWidth = 1.5;

for (let i = 0; i < readings.length; i++) {

    let x = i * width / readings.length;
    let y = yPosition(readings[i]);

    if (i === 0) {
        ctx.moveTo(x, y);
    } else {
        ctx.lineTo(x, y);
    }

}

ctx.stroke();

</script>

</body>
</html>
"""

    return html


# ==========================================
# WEB SERVER
# ==========================================

class DashboardHandler(BaseHTTPRequestHandler):

    def do_GET(self):

        if self.path == "/":

            content = create_dashboard().encode("utf-8")

            self.send_response(200)

            self.send_header(
                "Content-Type",
                "text/html; charset=utf-8"
            )

            self.send_header(
                "Content-Length",
                str(len(content))
            )

            self.end_headers()

            self.wfile.write(content)

        elif self.path == "/download":

            output = io.StringIO()

            writer = csv.writer(output)

            writer.writerow([
                "Time",
                "Sensor Reading",
                "Actual Anomaly",
                "Predicted Anomaly",
                "Log Likelihood"
            ])

            for i in range(TEST_SIZE):

                writer.writerow([
                    i,
                    round(test_data[i], 3),
                    actual_labels[i],
                    predicted_labels[i],
                    round(likelihoods[i], 5)
                ])

            content = output.getvalue().encode("utf-8")

            self.send_response(200)

            self.send_header(
                "Content-Type",
                "text/csv"
            )

            self.send_header(
                "Content-Disposition",
                "attachment; filename=HMM_Anomaly_Report.csv"
            )

            self.send_header(
                "Content-Length",
                str(len(content))
            )

            self.end_headers()

            self.wfile.write(content)

        else:

            self.send_response(404)
            self.end_headers()


# ==========================================
# START APPLICATION
# ==========================================

if __name__ == "__main__":

    server = HTTPServer(
        ("127.0.0.1", 5000),
        DashboardHandler
    )

    print("\n===================================")
    print(" HMM ANOMALY DETECTOR")
    print("===================================")
    print("Server running at:")
    print("http://127.0.0.1:5000")
    print("Press CTRL+C to stop.")
    print("===================================\n")

    server.serve_forever()