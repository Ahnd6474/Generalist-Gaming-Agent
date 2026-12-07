"""Small pixel/context encoder, IQL heads and action-conditioned latent model."""

import torch
from torch import nn

from .replay import CONTEXT_SIZE


class GamingModel(nn.Module):
    def __init__(self, actions: int, latent_size=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(6, 16, 4, 2, 1),
            nn.SiLU(),
            nn.Conv2d(16, 32, 4, 2, 1),
            nn.SiLU(),
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.SiLU(),
            nn.Conv2d(64, 64, 4, 2, 1),
            nn.SiLU(),
            nn.Flatten(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(1024 + CONTEXT_SIZE, latent_size),
            nn.LayerNorm(latent_size),
            nn.SiLU(),
        )
        self.actor = nn.Linear(latent_size, actions)
        self.value = nn.Linear(latent_size, 1)
        self.q1 = nn.Linear(latent_size, actions)
        self.q2 = nn.Linear(latent_size, actions)
        self.action_embedding = nn.Embedding(actions, 32)
        self.dynamics = nn.Sequential(
            nn.Linear(latent_size + 33, latent_size),
            nn.SiLU(),
            nn.Linear(latent_size, latent_size),
        )
        self.reward = nn.Linear(latent_size, 1)
        self.termination = nn.Linear(latent_size, 1)
        self.decoder_input = nn.Linear(latent_size, 32 * 4 * 4)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(32, 32, 4, 2, 1),
            nn.SiLU(),
            nn.ConvTranspose2d(32, 16, 4, 2, 1),
            nn.SiLU(),
            nn.ConvTranspose2d(16, 8, 4, 2, 1),
            nn.SiLU(),
            nn.ConvTranspose2d(8, 3, 4, 2, 1),
            nn.Sigmoid(),
        )

    def encode(self, images, context):
        return self.fusion(torch.cat((self.encoder(images), context), dim=-1))

    def reconstruct(self, latent):
        return self.decoder(self.decoder_input(latent).reshape(-1, 32, 4, 4))

    def predict(self, latent, actions, dt):
        inputs = torch.cat(
            (latent, self.action_embedding(actions), dt[:, None]), dim=-1
        )
        following = latent + self.dynamics(inputs)
        return (
            following,
            self.reward(following).squeeze(-1),
            self.termination(following).squeeze(-1),
        )
