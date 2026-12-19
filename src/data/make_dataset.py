"""Generate deterministic fictional churn records for reproducible experiments."""
import pandas as pd
import numpy as np
import yaml
from pathlib import Path


def generate_churn_dataset(n_samples: int = 1000, random_state: int = 42) -> pd.DataFrame:
    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    rng = np.random.default_rng(random_state)
    df = pd.DataFrame({
        "tenure": rng.integers(1, 72, n_samples),
        "monthly_charges": np.round(rng.uniform(20., 120., n_samples), 2),
        "contract_type": rng.choice(["Month-to-month", "One year", "Two year"], n_samples),
        "internet_service": rng.choice(["DSL", "Fiber optic", "No"], n_samples),
        "tech_support": rng.choice(["Yes", "No"], n_samples),
        "online_security": rng.choice(["Yes", "No"], n_samples),
        "payment_method": rng.choice(["Electronic check", "Credit card (automatic)", "Bank transfer (automatic)", "Mailed check"], n_samples),
        "senior_citizen": rng.integers(0, 2, n_samples),
        "partner": rng.choice(["Yes", "No"], n_samples),
        "dependents": rng.choice(["Yes", "No"], n_samples),
    })
    df["total_charges"] = np.round(df["tenure"] * df["monthly_charges"] * rng.uniform(.9, 1.1, n_samples), 2)
    probability = (.05 + .30 * (df["contract_type"] == "Month-to-month")
                   + .20 * (df["tenure"] < 12) + .15 * (df["monthly_charges"] > 80)
                   + .10 * (df["tech_support"] == "No"))
    df["churn"] = rng.binomial(1, np.clip(probability, 0, 1))
    return df


def main():
    config = yaml.safe_load(Path("config/config.yaml").read_text())
    data = config["data"]
    df = generate_churn_dataset(random_state=data["random_state"])
    output = Path(data["raw_path"])
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    print(f"Generated {len(df)} synthetic records at {output}")


if __name__ == "__main__":
    main()
