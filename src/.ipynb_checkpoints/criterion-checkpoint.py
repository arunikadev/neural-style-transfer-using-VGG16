from torch.nn.functional import mse_loss
from src.utils import gram_matrix

def criterion(content_features, style_features, output_content, output_styles, content_weight=1, style_weight=1e6):
    # Content Loss
    content_loss = 0
    for c, o in zip(content_features, output_content):
        content_loss =+ mse_loss(c, o)
    
    # Style Loss
    style_loss = 0
    for s, o in zip(content_features, output_content):
        style_texture = gram_matrix(s)
        output_texture = gram_matrix(o)
        style_loss =+ mse_loss(style_texture, output_texture)

    # Total Loss
    loss = content_weight * content_loss + style_weight * style_loss 
    return loss