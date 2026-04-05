from omegaconf import OmegaConf
from rnn_trainer import BrainToTextDecoder_Trainer
# from lqssm_trainer import BrainToTextSSMDecoder_Trainer
# from denssm_trainer import BrainToTextDenDecoder_Trainer

args = OmegaConf.load('rnn_args.yaml')
trainer = BrainToTextDecoder_Trainer(args)

# args = OmegaConf.load('lqssm_args.yaml')
# trainer = BrainToTextSSMDecoder_Trainer(args)
# args = OmegaConf.load('denssm_args.yaml')
# trainer = BrainToTextDenDecoder_Trainer(args)

metrics = trainer.train()