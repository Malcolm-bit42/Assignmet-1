from config import TransformerConfig
from model import TransformerLM
from utils import parameter_breakdown

config_1 = TransformerConfig(ffn_type="swiglu")
model_1  =TransformerLM(config_1)

model_1_params =parameter_breakdown(model_1)
print(f"parameter count for swiglu:\n {model_1_params}")

config_2=TransformerConfig(ffn_type="relu")
model_2 = TransformerLM(config_2)

model_2_params = parameter_breakdown(model_2)
print(f"parameters breakdown for relu: \n {model_2_params}")