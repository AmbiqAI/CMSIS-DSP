"""Generate deterministic references for the Track G support and Gaussian Bayes remainder suite."""
import os

import numpy as np

import Tools

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(HERE, "..", "Patterns", "DSP", "Support", "TrackGSupportBayesF32")
SIZES = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17)


def vector(kind, values):
    if kind == "f32":
        letter, convert = "W", Tools.float_to_hex
    elif kind == "f64":
        letter, convert = "D", Tools.float64_to_hex
    else:
        letter = "H"
        convert = lambda value: f"0x{int(value) & 0xffff:04x}"
    lines = [letter, str(len(values))]
    for value in values:
        lines.extend((f"// {value}", convert(value)))
    return "\n".join(lines) + "\n"


def patterns():
    rng = np.random.default_rng(20261203)
    inputs = rng.uniform(-0.9, 0.9, 17).astype(np.float32)
    inputs[0] = np.float32(-0.0)
    inputs[1] = np.float32(2.0**-149)
    inputs[2] = np.float32(-(2.0**-149))
    weights = rng.uniform(0.1, 2.0, 17).astype(np.float32)
    sizes = np.asarray(SIZES, dtype=np.int16)
    fill_value = np.float32(1.25)

    copy_ref = np.concatenate([inputs[:n] for n in SIZES])
    fill_ref = np.full(copy_ref.size, fill_value, dtype=np.float32)
    convert_ref = copy_ref.astype(np.float64)
    average_ref = np.asarray([
        np.sum(inputs[:n].astype(np.float64) * weights[:n].astype(np.float64), dtype=np.float64)
        / np.sum(weights[:n].astype(np.float64), dtype=np.float64)
        for n in SIZES if n
    ], dtype=np.float64)

    theta = np.asarray([-0.5, 0.1, 0.65], dtype=np.float32)
    sigma = np.asarray([0.8, 1.1, 0.7], dtype=np.float32)
    priors = np.asarray([0.2, 0.3, 0.5], dtype=np.float32)
    epsilon = np.float32(1.0e-6)
    params = np.concatenate((theta, sigma, priors, np.asarray([epsilon], dtype=np.float32)))
    x64 = inputs.astype(np.float64)
    scores = []
    predictions = []
    for n in SIZES:
        class_scores = []
        for c in range(3):
            var = np.float64(sigma[c]) + np.float64(epsilon)
            class_scores.append(
                -0.5 * np.sum(np.log(2.0 * np.pi * var) + (x64[:n] - np.float64(theta[c])) ** 2 / var)
                + np.log(np.float64(priors[c]))
            )
        scores.extend(class_scores)
        predictions.append(int(np.argmax(class_scores)))

    return {
        "Inputs1_f32.txt": vector("f32", inputs),
        "Weights1_f32.txt": vector("f32", weights),
        "Sizes1_s16.txt": vector("s16", sizes),
        "CopyRef1_f32.txt": vector("f32", copy_ref),
        "FillRef1_f32.txt": vector("f32", fill_ref),
        "ConvertRef1_f64.txt": vector("f64", convert_ref),
        "AverageRef1_f64.txt": vector("f64", average_ref),
        "BayesParams1_f32.txt": vector("f32", params),
        "BayesRef1_f64.txt": vector("f64", scores),
        "PredictRef1_s16.txt": vector("s16", predictions),
    }


def generatePatterns():
    os.makedirs(FOLDER, exist_ok=True)
    for name, contents in patterns().items():
        with open(os.path.join(FOLDER, name), "w") as output:
            output.write(contents)


if __name__ == "__main__":
    generatePatterns()
