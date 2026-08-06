## Stage 0 — Production Problem and System Requirements

The Bank Marketing Prediction Platform will estimate the probability that an eligible customer will subscribe to a term deposit. Its main purpose is to help the bank rank customers and use marketing resources more efficiently.

The project is a supervised binary-classification problem. Class `1` represents a customer who subscribes within 30 days of campaign contact, while class `0` represents a customer who does not subscribe within that period. Predictions must be created before customer contact, using only information available at that time.

The platform will primarily support batch scoring for campaign planning and will also provide real-time predictions. Model evaluation will prioritize recall, precision, F1, PR-AUC, probability calibration, and business campaign performance. Accuracy will be reported but will not be the main metric.

The real-time service will target p95 latency below 300 milliseconds, 99.5% monthly availability, normal traffic of 1–5 requests per second, bursts of up to 20 requests per second, and batch scoring of up to 100,000 customers.

Every prediction will include a prediction ID, customer ID, campaign ID, probability, predicted class, threshold, timestamp, and model version. Actual subscription outcomes will arrive later and will be connected to earlier predictions for production-performance monitoring and retraining.

Retraining will be evaluated monthly and triggered by sufficient new labeled data, performance degradation, data drift, calibration decline, or important business changes. A candidate model must pass validation, quality, latency, reproducibility, and deployment-safety checks before replacing the current champion model.
## Development Workflow

This project uses feature branches and pull requests. Stable production-ready changes are merged into the `main` branch after review and testing.