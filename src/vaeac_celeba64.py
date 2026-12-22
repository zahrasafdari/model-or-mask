"""VAEAC networks for 64x64x3 images.

This is upstream celeba_model/model.py (designed for 128x128 crops, seven 2x poolings to 1x1)
with its FIRST resolution stage removed (the four 8-channel ResBlocks at 128x128 and the pooling
that follows them), so a 64x64 input reaches 1x1 after six poolings. All other layers, widths,
the Gaussian likelihood (min_sigma 1e-2), Adam(lr 2e-4), batch size 16 and the VLB scaling
convention (divide by the number of pixels per channel, here 64**2) are unchanged.
"""
from torch import nn
from torch.optim import Adam

IMAGE_SIZE = 64
BATCH_SIZE = 16
LR = 2e-4
VLB_SCALE_FACTOR = IMAGE_SIZE ** 2
MIN_SIGMA = 1e-2


def optimizer(parameters):
    return Adam(parameters, lr=LR)


def build_networks(mods):
    """Return (proposal, prior, generative) built from upstream layers. Consumes torch RNG."""
    nu = mods["nn_utils"]
    ResBlock, MemoryLayer, SkipConnection = nu.ResBlock, nu.MemoryLayer, nu.SkipConnection

    def MLPBlock(dim):
        return SkipConnection(nn.BatchNorm2d(dim), nn.LeakyReLU(), nn.Conv2d(dim, dim, 1))

    proposal = nn.Sequential(
        nn.Conv2d(6, 8, 1),
        ResBlock(8, 8), ResBlock(8, 8), ResBlock(8, 8), ResBlock(8, 8),
        nn.AvgPool2d(2, 2), nn.Conv2d(8, 16, 1),
        ResBlock(16, 8), ResBlock(16, 8), ResBlock(16, 8), ResBlock(16, 8),
        nn.AvgPool2d(2, 2), nn.Conv2d(16, 32, 1),
        ResBlock(32, 16), ResBlock(32, 16), ResBlock(32, 16), ResBlock(32, 16),
        nn.AvgPool2d(2, 2), nn.Conv2d(32, 64, 1),
        ResBlock(64, 32), ResBlock(64, 32), ResBlock(64, 32), ResBlock(64, 32),
        nn.AvgPool2d(2, 2), nn.Conv2d(64, 128, 1),
        ResBlock(128, 64), ResBlock(128, 64), ResBlock(128, 64), ResBlock(128, 64),
        nn.AvgPool2d(2, 2), nn.Conv2d(128, 256, 1),
        ResBlock(256, 128), ResBlock(256, 128), ResBlock(256, 128), ResBlock(256, 128),
        nn.AvgPool2d(2, 2), nn.Conv2d(256, 512, 1),
        MLPBlock(512), MLPBlock(512), MLPBlock(512), MLPBlock(512),
    )
    prior = nn.Sequential(
        MemoryLayer('#0'),
        nn.Conv2d(6, 8, 1),
        ResBlock(8, 8), ResBlock(8, 8), ResBlock(8, 8), ResBlock(8, 8),
        MemoryLayer('#2'),
        nn.AvgPool2d(2, 2), nn.Conv2d(8, 16, 1),
        ResBlock(16, 8), ResBlock(16, 8), ResBlock(16, 8), ResBlock(16, 8),
        MemoryLayer('#3'),
        nn.AvgPool2d(2, 2), nn.Conv2d(16, 32, 1),
        ResBlock(32, 16), ResBlock(32, 16), ResBlock(32, 16), ResBlock(32, 16),
        MemoryLayer('#4'),
        nn.AvgPool2d(2, 2), nn.Conv2d(32, 64, 1),
        ResBlock(64, 32), ResBlock(64, 32), ResBlock(64, 32), ResBlock(64, 32),
        MemoryLayer('#5'),
        nn.AvgPool2d(2, 2), nn.Conv2d(64, 128, 1),
        ResBlock(128, 64), ResBlock(128, 64), ResBlock(128, 64), ResBlock(128, 64),
        MemoryLayer('#6'),
        nn.AvgPool2d(2, 2), nn.Conv2d(128, 256, 1),
        ResBlock(256, 128), ResBlock(256, 128), ResBlock(256, 128), ResBlock(256, 128),
        MemoryLayer('#7'),
        nn.AvgPool2d(2, 2), nn.Conv2d(256, 512, 1),
        MLPBlock(512), MLPBlock(512), MLPBlock(512), MLPBlock(512),
    )
    generative = nn.Sequential(
        nn.Conv2d(256, 256, 1),
        MLPBlock(256), MLPBlock(256), MLPBlock(256), MLPBlock(256),
        nn.Conv2d(256, 128, 1), nn.Upsample(scale_factor=2),
        MemoryLayer('#7', True), nn.Conv2d(384, 128, 1),
        ResBlock(128, 64), ResBlock(128, 64), ResBlock(128, 64), ResBlock(128, 64),
        nn.Conv2d(128, 64, 1), nn.Upsample(scale_factor=2),
        MemoryLayer('#6', True), nn.Conv2d(192, 64, 1),
        ResBlock(64, 32), ResBlock(64, 32), ResBlock(64, 32), ResBlock(64, 32),
        nn.Conv2d(64, 32, 1), nn.Upsample(scale_factor=2),
        MemoryLayer('#5', True), nn.Conv2d(96, 32, 1),
        ResBlock(32, 16), ResBlock(32, 16), ResBlock(32, 16), ResBlock(32, 16),
        nn.Conv2d(32, 16, 1), nn.Upsample(scale_factor=2),
        MemoryLayer('#4', True), nn.Conv2d(48, 16, 1),
        ResBlock(16, 8), ResBlock(16, 8), ResBlock(16, 8), ResBlock(16, 8),
        nn.Conv2d(16, 8, 1), nn.Upsample(scale_factor=2),
        MemoryLayer('#3', True), nn.Conv2d(24, 8, 1),
        ResBlock(8, 8), ResBlock(8, 8), ResBlock(8, 8), ResBlock(8, 8),
        nn.Upsample(scale_factor=2),
        MemoryLayer('#2', True), nn.Conv2d(16, 8, 1),
        ResBlock(8, 8), ResBlock(8, 8), ResBlock(8, 8), ResBlock(8, 8),
        MemoryLayer('#0', True), nn.Conv2d(14, 8, 1),
        ResBlock(8, 8), ResBlock(8, 8), ResBlock(8, 8), ResBlock(8, 8),
        nn.Conv2d(8, 6, 1),
    )
    return proposal, prior, generative
