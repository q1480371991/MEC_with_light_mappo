import torch
import torch.nn as nn


class VariableInputSizeTransformer(nn.Module):
    def __init__(self, d_model, num_heads, num_layers, num_classes, padding_value=0):
        super(VariableInputSizeTransformer, self).__init__()
        self.d_model = d_model
        self.padding_value = padding_value

        # Linear layer to project input features to the fixed d_model size
        self.embedding = nn.Linear(64, d_model)  # Adjust input size if needed

        # Define the TransformerEncoder layer
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=num_heads)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Final classification layer
        self.fc = nn.Linear(d_model, num_classes)

    def create_padding_mask(self, seq):
        """
        Create a padding mask for sequences.

        Args:
            seq (torch.Tensor): Input sequence of shape (batch_size, sequence_length, d_model).

        Returns:
            torch.Tensor: Padding mask of shape (batch_size, sequence_length).
        """
        batch_size, seq_length, _ = seq.size()
        padding_mask = torch.ones(batch_size, seq_length, dtype=torch.bool, device=seq.device)
        if self.padding_value is not None:
            padding_mask = (seq[:, :, 0] != self.padding_value)
        return padding_mask

    def forward(self, x):
        # Project to the desired d_model size
        x = self.embedding(x)

        # Create padding mask
        padding_mask = self.create_padding_mask(x)

        # Apply TransformerEncoder
        x = self.transformer_encoder(x.permute(1, 0, 2), src_key_padding_mask=padding_mask.permute(1, 0))

        # Process the output with a linear layer
        x = self.fc(x.mean(dim=0))  # Example pooling (mean) over sequence dimension
        return x


# Example usage
batch_size = 1
d_model = 128
num_heads = 4
num_layers = 2
num_classes = 10

model = VariableInputSizeTransformer(d_model, num_heads, num_layers, num_classes)

# Simulated inputs
input_64 = torch.rand(batch_size, 1, 64)  # Shape (1, 1, 64)
input_60 = torch.rand(batch_size, 1, 60)  # Shape (1, 1, 60)

# Apply the model
output_64 = model(input_64)
print(output_64.shape)  # Should be (1, num_classes)

output_60 = model(input_60)

print(output_60.shape)  # Should be (1, num_classes)
