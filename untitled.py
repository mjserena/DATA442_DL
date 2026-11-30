class MsPacmanDQN_FC128(nn.Module):
    """
    Variant of the baseline MsPacmanDQN architecture that reduces the first
    fully connected layer from 512 to 128 neurons.

    All convolutional layers and activation functions remain unchanged.

    This experiment evaluates whether reducing the number of trainable
    parameters affects gameplay performance.
    """

    model_name = "Reduced FC (128)"
    # Trainable parameters: 479,844
    # Reduction from baseline: 71.5%

    def __init__(self, num_actions, in_channels=4):
        super().__init__()
        # Input: (batch, in_channels=4, 84, 84)

        # Convolutional layers identical to baseline architecture
        # Reduce spatial dimensions from 84x84 to 7x7
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)

        # Fully connected layers
        # Flatten 64 feature maps of size 7x7 = 3136 units
        # Reduce FC1 from 512 to 128 neurons
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.out = nn.Linear(128, num_actions)

    def forward(self, x):
        # Normalize raw pixel values from [0, 255] to [0, 1]
        x = x / 255.0

        # Apply convolutional layers with ReLU activations
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))

        # Flatten all feature maps into a single vector per sample
        x = x.view(x.size(0), -1)

        # Fully connected layers (dense representation → Q-values)
        x = F.relu(self.fc1(x))
        return self.out(x)  # Q-values for all actions