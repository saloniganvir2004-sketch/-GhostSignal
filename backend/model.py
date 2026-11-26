import torch
import torch.nn as nn


class Generator(nn.Module):

    def __init__(self, input_dim, hidden_dim=64, latent_dim=32):
        super().__init__()

        self.encoder = nn.LSTM(
            input_dim,
            hidden_dim,
            batch_first=True
        )

        self.to_latent = nn.Linear(hidden_dim, latent_dim)

        self.from_latent = nn.Linear(latent_dim, hidden_dim)

        self.decoder = nn.LSTM(
            hidden_dim,
            hidden_dim,
            batch_first=True
        )

        self.output_layer = nn.Linear(hidden_dim, input_dim)

    def forward(self, x):

        _, (hidden, _) = self.encoder(x)

        latent = self.to_latent(hidden[-1])

        repeated = self.from_latent(latent).unsqueeze(1)

        repeated = repeated.repeat(1, x.size(1), 1)

        decoded, _ = self.decoder(repeated)

        reconstructed = self.output_layer(decoded)

        return reconstructed, latent


class Discriminator(nn.Module):

    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()

        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            batch_first=True
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.LeakyReLU(0.2),
            nn.Linear(32, 1)
        )

    def forward(self, x):

        _, (hidden, _) = self.lstm(x)

        return self.classifier(hidden[-1])
