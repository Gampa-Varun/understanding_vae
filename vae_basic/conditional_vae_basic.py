import torch
import matplotlib.pyplot as plt
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2

torch.set_float32_matmul_precision("high")


device = "cuda" if torch.cuda.is_available() else "cpu"

training_data = datasets.FashionMNIST(
    root = "data",
    train = True,
    download = True,
    transform = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
)

test_data = datasets.FashionMNIST(
    root = "data",
    train = False,
    download = True,
    transform = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
)


batch_size = 64

train_dataloader = DataLoader(training_data, batch_size=batch_size,shuffle=True)
test_dataloader = DataLoader(test_data, batch_size=batch_size)



for X,y in train_dataloader:
    print(f"Shape of input, [N,C,H,W]: {X.shape}")
    print(f"Shape of y:  {y.shape}, {y.dtype}")
    break


class encoder(nn.Module):

    def __init__(self):
        super().__init__()
        self.cn1 = nn.Conv2d(
                in_channels=1,      # Input channels (e.g., 3 for RGB, 1 for grayscale)
                out_channels=16,    # Number of filters/feature maps produced
                kernel_size=3,      # Size of the sliding window (3x3)
                stride=1,           # Step size of the kernel across the input
                padding=1           # Zero-padding added around the borders
            )
        self.act = nn.ReLU()
        self.cn2 = nn.Conv2d(
            in_channels=16,
            out_channels=16,
            kernel_size=3,
            stride=2,
            padding=1
        )
        self.act2 = nn.ReLU()
        self.cn3 = nn.Conv2d(
                in_channels=16,      # Input channels (e.g., 3 for RGB, 1 for grayscale)
                out_channels=32,    # Number of filters/feature maps produced
                kernel_size=3,      # Size of the sliding window (3x3)
                stride=1,           # Step size of the kernel across the input
                padding=1           # Zero-padding added around the borders
            )

        self.act3 = nn.ReLU()
        self.cn4 = nn.Conv2d(
            in_channels=32,
            out_channels=32,
            kernel_size=3,
            stride=2,
            padding=1
        )
        self.act4 = nn.ReLU()
        self.cn5 = nn.Conv2d(
            in_channels=32,
            out_channels=32,
            kernel_size=5,
            stride=1,
            padding=0
        )

        self.encoder_network = nn.Sequential(
            self.cn1,self.act,self.cn2,self.act2,self.cn3,self.act3,self.cn4,self.act4,self.cn5,self.act
        )
        self.final_layer_mean = nn.Linear(298,100)
        self.final_layer_log_var = nn.Linear(298,100)


    def forward(self,X,y):

        X = self.encoder_network(X)
        X = X.flatten(start_dim=1)
        X = torch.cat([X,y],dim=1)
        M = self.final_layer_mean(X)
        log_var = self.final_layer_log_var(X)
        return M, log_var


class sampling(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self,mean,log_var):
        std_dev = torch.exp(0.5 * log_var)
        eps = torch.randn_like(mean)

        if self.training:
            return mean + eps * std_dev
        else: 
            return mean
        
class decoder(nn.Module):

    def __init__(self):
        super().__init__()

        self.first_linear = nn.Linear(110,288)

        self.cn5 = nn.ConvTranspose2d(
            in_channels=32,
            out_channels=32,
            kernel_size=5,
            stride=1,
            padding=0
        )
        self.act4 = nn.ReLU()
        self.cn4 = nn.ConvTranspose2d(
            in_channels=32,
            out_channels=32,
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1
        )
        self.act3 = nn.ReLU()
        self.cn3 = nn.ConvTranspose2d(
            in_channels=32,
            out_channels=16,
            kernel_size=3,
            stride=1,
            padding=1
        )
        self.act2 = nn.ReLU()
        self.cn2 = nn.ConvTranspose2d(
            in_channels=16,
            out_channels=16,
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1
        )
        self.act = nn.ReLU()
        self.cn1 = nn.ConvTranspose2d(
            in_channels=16,
            out_channels=1,
            kernel_size=3,
            stride=1,
            padding=1
        )
        self.output_act = nn.Sigmoid()

        self.decoder_network = nn.Sequential(
            self.cn5,
            self.act4,
            self.cn4,
            self.act3,
            self.cn3,
            self.act2,
            self.cn2,
            self.act,
            self.cn1,
            self.output_act
        )

    def forward(self,X,y):
        X = torch.cat([X,y],dim=1)
        X = self.first_linear(X)
        X = self.act(X)
        X = X.reshape(X.shape[0], 32, 3, 3)
        return self.decoder_network(X)


class cvae(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = encoder()
        self.sampler = sampling()
        self.decoder = decoder()

    def forward(self,X,y):
        mean, log_var = self.encoder(X,y)
        latent = self.sampler(mean,log_var)
        reconstruction = self.decoder(latent,y)
        reconstruction_loss = 0.5 * (reconstruction - X).square().sum()
        kl_div_loss = -0.5 * torch.sum(
            1 + log_var - mean.pow(2) - log_var.exp()
        )
        loss = reconstruction_loss + kl_div_loss
        loss = loss/(X.shape[0])
        return reconstruction, loss

    @torch.no_grad()
    def generate(self,random_input,label):
        reconstruct = self.decoder(random_input,label)
        return reconstruct

        


model = cvae().to(device)

model = torch.compile(model)

total_params = 0

for params in model.parameters():
    total_params += params.numel()

print("total params: ", total_params)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

epochs = 40

total_loss = 0
num_classes = 10


for i in range(epochs):
    for X,y in train_dataloader:

        X = X.to(device)
        y_one_hot = torch.nn.functional.one_hot(y, num_classes=num_classes).float()
        y = y_one_hot.to(device)

        output, loss = model(X,y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        total_loss += loss.item()*X.size(0)

    print(total_loss/len(train_dataloader.dataset))
    total_loss = 0

model.eval()
with torch.inference_mode():
    X, y = next(iter(test_dataloader))
    X = X.to(device)
    y_one_hot = torch.nn.functional.one_hot(y, num_classes=num_classes).float()
    y = y_one_hot.to(device)
    output, _ = model(X,y)

idx = 0
fig, axes = plt.subplots(1, 2)
axes[0].imshow(X[idx, 0].cpu(), cmap="gray", vmin=0, vmax=1)
axes[0].set_title("Input")
axes[0].axis("off")
axes[1].imshow(output[idx, 0].cpu(), cmap="gray", vmin=0, vmax=1)
axes[1].set_title("Reconstruction")
axes[1].axis("off")
plt.tight_layout()
plt.savefig("cvae_reconstruction.png")
plt.show()



with torch.inference_mode():
    random_input = torch.randn(16, 100, device=device)
    labels = torch.randint(
        low=0,
        high=num_classes,
        size=(16,),
        device=device
    )

    y = torch.nn.functional.one_hot(
        labels,
        num_classes=num_classes
    ).float()

    generated_output = model.generate(
        random_input,
        y
    )

fig, axes = plt.subplots(4, 4, figsize=(8, 8))
for i, ax in enumerate(axes.flat):
    ax.imshow(generated_output[i, 0].cpu(), cmap="gray", vmin=0, vmax=1)
    ax.set_title(f"Class {labels[i].item()}")
    ax.axis("off")
fig.suptitle("16 samples generated from N(0, I)")
plt.tight_layout()
plt.savefig("cvae_generated_samples.png")
plt.show()

print(loss.item())