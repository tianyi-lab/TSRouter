"""
TS-Router: Entry point for data construction and GNN training.

Usage:
    python run_exp.py                          # Full pipeline
    python run_exp.py --skip_data              # Skip data construction, train only
    python run_exp.py --config configs/config.yaml
"""

import os
import sys
import yaml
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'model'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'data_processing'))


def main():
    parser = argparse.ArgumentParser(description="TS-Router: Time Series Modality + Model Routing")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--skip_data", action="store_true", help="Skip data construction if router_data.csv exists")
    parser.add_argument("--scenario", type=str, default=None,
                        choices=["Performance First", "Balance", "Cost First"],
                        help="Override scenario in config")
    parser.add_argument("--alpha", type=float, default=None,
                        help="Custom alpha weight for effect (beta = 1 - alpha)")
    args = parser.parse_args()

    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    if args.scenario is not None:
        config['scenario'] = args.scenario

    # Support arbitrary alpha/beta via --alpha flag
    if args.alpha is not None:
        config['alpha'] = args.alpha
        config['beta'] = round(1.0 - args.alpha, 4)
        scenario_tag = f"alpha_{args.alpha:.1f}"
    else:
        scenario_tag = config['scenario'].lower().replace(' ', '_')

    # Use scenario-specific model path so each scenario saves separately
    base_model_path = config['model_path']          # e.g. model_path/best_model.pth
    stem, ext = os.path.splitext(base_model_path)
    config['model_path'] = f"{stem}_{scenario_tag}{ext}"

    # Step 1: Construct training data
    data_path = config['saved_router_data_path']
    emb_path = config['candidate_embedding_path']

    if not args.skip_data or not os.path.exists(data_path):
        print("=" * 60)
        print("Phase 1: Constructing Training Data")
        print("=" * 60)
        from construct_router_data import construct_router_data
        construct_router_data(config)
    else:
        print(f"Skipping data construction, using existing: {data_path}")

    # Step 1.5: Compute TS statistical features + task node features
    data_dir = os.path.dirname(data_path)
    task_node_path = os.path.join(data_dir, "task_node_features.npy")
    if not os.path.exists(task_node_path):
        print("\n" + "=" * 60)
        print("Phase 1.5: Computing task node features")
        print("=" * 60)
        from compute_ts_features import compute_and_save
        compute_and_save(config)
    else:
        print(f"Task node features already exist: {task_node_path}")

    # Step 2: Train GNN
    print("\n" + "=" * 60)
    print("Phase 2: Training GNN Router")
    print("=" * 60)

    os.makedirs(os.path.dirname(config['model_path']), exist_ok=True)

    from ts_router import TSRouterPrediction
    router = TSRouterPrediction(
        router_data_path=data_path,
        model_desc_path=config['model_descriptions_path'],
        candidate_embedding_path=emb_path,
        config=config,
    )

    # Step 3: Test and decode
    print("\n" + "=" * 60)
    print("Phase 3: Test & Decode Predictions")
    print("=" * 60)
    router.test_GNN()

    print("\n" + "=" * 60)
    print("Done! Model saved to:", config['model_path'])
    print("=" * 60)


if __name__ == "__main__":
    main()
