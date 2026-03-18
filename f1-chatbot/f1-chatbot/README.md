# F1-CHATBOT (Federated Learning Starter)

## Quick start
1. Create/confirm `base/base_model.h5` and copy to `shared/global_model.h5`.
2. Put your dataset for the client at `client_template/computer.csv`.
3. Edit `client_template/client_config.yaml` paths if needed.
4. Run a client round:
   ```bash
   cd client_template
   python client.py --round_id 1 --config client_config.yaml
