from pathlib import Path

def get_config():
    config = {
        'd_model': 512,
        'seq_len': 350,
        'batch_size': 8,
        'num_epochs': 20,
        'learning_rate': 1e-4,
        "lang_src": "en",
        "lang_tgt": "it",
        'model_basename': 'tmodel_',
        'model_folder': "weights",
        'preload': None,
        'tokenizer_file': "tokenizer_{0}.json",
        'experiment_name': "runs/tmodel",
    }
    
    return config

def get_weights_file_path(config, epoch: str):
    model_folder = config['model_folder'] 
    model_basename = config['model_basename']
    model_filename = f"{model_basename}{epoch}.pth"
    return str(Path('.') / model_folder / model_filename)