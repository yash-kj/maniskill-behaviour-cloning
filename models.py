import torch

def setup_resnet(obs_kwargs):
    import torchvision
    import torchvision.models as models

    if obs_kwargs["vision"]["pretrained"]:
        vision_model = models.resnet18(weights="DEFAULT")

        if(obs_kwargs["vision"]["freeze_backbone_weights"]):
            for param in vision_model.parameters():
                param.requires_grad = False

        if(obs_kwargs["vision"]["use_spatial_softmax"]):
            embedding_layer = torch.nn.Linear(2*vision_model.fc.in_features,obs_kwargs["vision"]["embedding_dim"])
            vision_model.avgpool = SpatialSoftmax()
        else:
            embedding_layer = torch.nn.Linear(vision_model.fc.in_features,obs_kwargs["vision"]["embedding_dim"])
            
        vision_model.fc = torch.nn.Identity() #Remove last fc layer since we plan to create another one with custom LR

        #vision_model.fc = torch.nn.Linear(vision_model.fc.in_features,obs_kwargs["vision"]["embedding_dim"])
        final_vision_model = torch.nn.Sequential(torchvision.transforms.Resize(224), #Resize to pre-trained dimensions of ResNet 
                                    vision_model)
        vision_embedding_model = torch.nn.Sequential(final_vision_model, embedding_layer)
        return vision_embedding_model
        
    else: 
        model = models.resnet18()
        if(obs_kwargs["vision"]["use_spatial_softmax"]):
            model.avgpool = SpatialSoftmax()
            model.fc = torch.nn.Linear(2*model.fc.in_features,obs_kwargs["vision"]["embedding_dim"])
        else: model.fc = torch.nn.Linear(model.fc.in_features,obs_kwargs["vision"]["embedding_dim"])

        return model

class MLPNetwork(torch.nn.Module):
  def __init__(self,
               input_dim : int,
               output_dim : int,
               hidden_layer_dim : int,
               n_hidden_layers : int = 3):

    super().__init__()
    self.model = torch.nn.Sequential(torch.nn.Linear(input_dim,hidden_layer_dim),torch.nn.ReLU())
    for _ in range(n_hidden_layers):
      self.model.append(torch.nn.Linear(hidden_layer_dim,hidden_layer_dim))
      self.model.append(torch.nn.ReLU())

    self.model.append(torch.nn.Linear(hidden_layer_dim,output_dim))

  def forward(self,x):
    return self.model(x)

class SpatialSoftmax(torch.nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self,x):
        b, c, h , w = x.shape
        spatial_softmax = torch.softmax(x.reshape(b,c,h*w),dim=-1)
        spatial_softmax = spatial_softmax.reshape(b,c,h,w)

        x_mask = torch.tensor([i for i in range(x.shape[-1])],device=x.device)
        x_mask = x_mask.repeat(x.shape[-2],1)

        y_mask = torch.tensor([i for i in range(x.shape[-2])],device=x.device).unsqueeze(-1)
        y_mask = y_mask.repeat(1,x.shape[-1])

        x_spatial_expectation = (x_mask*spatial_softmax).sum(dim=(-2,-1),keepdim=True)
        y_spatial_expectation = (y_mask*spatial_softmax).sum(dim=(-2,-1),keepdim=True)
        return torch.cat([x_spatial_expectation,y_spatial_expectation],dim=1)
    
class ResBlock(torch.nn.Module):
    def __init__(self,num_channels):
        super().__init__()

        self.conv_block = torch.nn.Sequential(torch.nn.Conv2d(num_channels,num_channels,kernel_size=3,padding=1),
        torch.nn.BatchNorm2d(num_channels),
        torch.nn.ReLU(),
        torch.nn.Conv2d(num_channels,num_channels,kernel_size=3,padding=1),
        torch.nn.BatchNorm2d(num_channels)
        )

    def forward(self,x):
        res_out = self.conv_block(x)
        return torch.relu(x + res_out)

class ConvBlock(torch.nn.Module):
    def __init__(self, input_channels, num_channels):
        super().__init__()
        self.model = torch.nn.Sequential(torch.nn.Conv2d(input_channels,num_channels,kernel_size=3,padding=1,stride=2),
                    torch.nn.BatchNorm2d(num_channels),
                    torch.nn.ReLU())
    def forward(self,x):
        return self.model(x)

class VisionEncoder(torch.nn.Module):
    def __init__(self, 
                 input_channels, 
                 num_channels, 
                 embedding_dim, 
                 image_dimension = 128, 
                 num_conv_blocks = 3):
        super().__init__()

        #Initial Conv. Layers
        modules = [ConvBlock(input_channels,num_channels)]
        for _ in range(num_conv_blocks-1):
            modules.append(ConvBlock(num_channels,num_channels))

        #Flattening to embedding_dim
        modules.append(torch.nn.Conv2d(num_channels,1,kernel_size=1))
        modules.append(torch.nn.BatchNorm2d(1))
        modules.append(torch.nn.ReLU())
        modules.append(torch.nn.Flatten())

        current_dimension = image_dimension//(2**num_conv_blocks)

        modules.append(torch.nn.Linear(current_dimension*current_dimension,embedding_dim))

        self.model = torch.nn.Sequential(*modules)
        
    def forward(self,x):
        return self.model(x)

class BCPolicy(torch.nn.Module):
    def __init__(self, action_dim, hidden_layer_dim, num_hidden_layers, observation_mode, obs_kwargs):
        super().__init__()

        self.observation_mode = observation_mode

        if observation_mode == "rgb":
            self._setup_vision(obs_kwargs)
            self.policy_input_dim = obs_kwargs["vision"]["embedding_dim"] + obs_kwargs["state"]["observation_dim"]
        elif observation_mode == "state_dict":
            self.policy_input_dim = obs_kwargs["state"]["observation_dim"]

        self.policy_head = MLPNetwork(self.policy_input_dim,action_dim, hidden_layer_dim, num_hidden_layers)

    def _setup_vision(self,obs_kwargs):

        if obs_kwargs["vision"]["resnet"]:
            self.vision_encoder = setup_resnet(obs_kwargs)
        else:
            input_channels = obs_kwargs["vision"]["input_num_channels"]
            num_channels = obs_kwargs["vision"]["num_channels"]
            embedding_dim = obs_kwargs["vision"]["embedding_dim"]
            image_dimension = obs_kwargs["vision"]["image_dimension"]
            num_conv_blocks = obs_kwargs["vision"]["num_conv_blocks"]

            self.vision_encoder = VisionEncoder(input_channels,
                                                num_channels,
                                                embedding_dim,
                                                image_dimension=image_dimension,
                                                num_conv_blocks=num_conv_blocks)
    # def forward(self,x):
    #     fwd = [x["state_observation"]]
        
    #     if self.observation_mode=="rgb": fwd.append(self.vision_encoder(x["image_observation"])) #Batch x embedding_dim

    #     fwd = torch.concatenate(fwd,dim=1)
    #     assert((fwd.shape)[-1]==self.policy_input_dim), f"Error in inputs, got {fwd.shape}"

    #     return self.policy_head(fwd)

    def compute_loss(
        self,
        batch : dict,
    ) -> torch.Tensor:
        #action_chunk -> b,chunk_sz,act_dim
        fwd = [batch["state_observation"]]
        if self.observation_mode=="rgb": fwd.append(self.vision_encoder(batch["image_observation"])) #Batch x embedding_dim
        fwd = torch.concatenate(fwd,dim=1)

        predicted_action = self.policy_head(fwd)
        target_action = batch["action"]
        assert(predicted_action.shape==target_action.shape), f"Mismatch in shape of predicated action : {predicted_action.shape} and target_action : {target_action.shape}"
        loss = torch.nn.functional.mse_loss(predicted_action,target_action)

        return loss
    
    def sample_action(self,
                      observation : torch.Tensor):
        fwd = [observation["state_observation"]]
        if self.observation_mode=="rgb": fwd.append(self.vision_encoder(observation["image_observation"])) #Batch x embedding_dim
        fwd = torch.concatenate(fwd,dim=1)
        predicted_action = self.policy_head(fwd)
        return predicted_action


class FlowMatchingPolicy(torch.nn.Module):
    """Predicts action chunks with a flow matching loss."""

    def __init__(
        self, action_dim, hidden_layer_dim, num_hidden_layers, observation_mode, obs_kwargs,
        chunk_size
    ) -> None:
        super().__init__()

        self.observation_mode = observation_mode
        self.chunk_size = chunk_size
        self.action_dim = action_dim

        if observation_mode == "rgb":
            self._setup_vision(obs_kwargs)
            self.obs_input_dim = obs_kwargs["vision"]["embedding_dim"] + obs_kwargs["state"]["observation_dim"]
        elif observation_mode == "state_dict":
            self.obs_input_dim = obs_kwargs["state"]["observation_dim"]

        self.policy_input_dim = self.obs_input_dim + chunk_size*action_dim + 1
        self.flattened_action_dim = chunk_size*action_dim

        self.policy_head = MLPNetwork(self.policy_input_dim,self.flattened_action_dim, hidden_layer_dim, num_hidden_layers)

    def _setup_vision(self,obs_kwargs):
    
        if obs_kwargs["vision"]["resnet"]:
            self.vision_encoder = setup_resnet(obs_kwargs)
        else:
            input_channels = obs_kwargs["vision"]["input_num_channels"]
            num_channels = obs_kwargs["vision"]["num_channels"]
            embedding_dim = obs_kwargs["vision"]["embedding_dim"]
            image_dimension = obs_kwargs["vision"]["image_dimension"]
            num_conv_blocks = obs_kwargs["vision"]["num_conv_blocks"]

            self.vision_encoder = VisionEncoder(input_channels,
                                                num_channels,
                                                embedding_dim,
                                                image_dimension=image_dimension,
                                                num_conv_blocks=num_conv_blocks)

    def compute_loss(
        self,
        batch : dict
    ) -> torch.Tensor:
        #action_chunk -> b,chunk_sz,act_dim

        fwd = [batch["state_observation"]]
        if self.observation_mode=="rgb": fwd.append(self.vision_encoder(batch["image_observation"])) #Batch x embedding_dim

        #fwd = torch.concatenate(fwd,dim=1)
        action_chunk = batch["action"]

        batch_size = action_chunk.shape[0]
        action_chunk = torch.reshape(action_chunk,(batch_size,self.flattened_action_dim))
        action_noise = torch.randn_like(action_chunk) # b,chunk_sz*act_dim
        target_velocity = action_chunk - action_noise

        tau = torch.rand(batch_size,1).to(action_chunk.device) #vector of sampled timesteps -> b,1
        action_tau = tau*action_chunk + (1-tau)*action_noise
        assert(action_tau.shape==(batch_size,self.flattened_action_dim)), f"expected interpolated actions of shape {batch_size},{self.flattened_action_dim} but got {action_tau.shape}"

        # ConCat state (b,obs_dim) + action_chunk (b,chunk_sz*act_dim) + tau (b,1) -> (b,obs_dim + chnk*act + 1)
        inp = torch.cat(fwd+[action_tau,tau],dim=1)
        assert(inp.shape==(batch_size,self.policy_input_dim)), f"expected concatenated input of shape {batch_size},{self.policy_input_dim} but got {inp.shape}"

        predicted_velocity = self.policy_head(inp) #b,chnk*act
        assert(predicted_velocity.shape==target_velocity.shape), f"Output shape mismatch predicted velocity shape : {predicted_velocity.shape} target velocity shape : {target_velocity.shape}"
        loss = torch.nn.functional.mse_loss(predicted_velocity,target_velocity)

        return loss

    def sample_actions(
        self,
        observation: torch.Tensor,
        *,
        num_steps: int = 10,
    ) -> torch.Tensor:
        shape = observation[list(observation.keys())[0]].shape
        device = observation[list(observation.keys())[0]].device

        batch_size = shape[0]
        action = torch.randn(batch_size,self.flattened_action_dim).to(device)
        for denoising_step in range(num_steps):
            tau = (denoising_step/num_steps)*torch.ones(batch_size,1).to(device)
            #tau = torch.tensor([[(denoising_step/num_steps)]*batch_size]).float()
            assert(tau.shape == (batch_size,1)),f'error in tau shape during sampling, got {tau.shape}'

            fwd = [observation["state_observation"]]
            if self.observation_mode=="rgb": fwd.append(self.vision_encoder(observation["image_observation"])) #Batch x embedding_dim

            inp = torch.cat(fwd+[action,tau],dim=1) 
            assert(inp.shape == (batch_size,self.policy_input_dim)) ,f"expected input of shape {batch_size,self.policy_input_dim} but got {inp.shape}"

            predicted_velocity_field = self.policy_head(inp) # batch_size,flattened_action_dim
            action = action + (1/num_steps)*predicted_velocity_field

        return torch.reshape(action,(batch_size,self.chunk_size,self.action_dim))
    


        