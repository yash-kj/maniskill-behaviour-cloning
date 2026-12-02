import torch

class FlowMatchingDeploymentWrapper(torch.nn.Module):
    def __init__(self,model,chunk_size,action_horizon,num_steps):
        super().__init__()
        assert(chunk_size>=action_horizon),f"Got chunk size {chunk_size} < action horizon {action_horizon}"
        self.model = model 
        self.chunk_size = chunk_size
        self.action_horizon = action_horizon
        self.num_steps = num_steps

        self.action_buffer = None
        self.remaining_actions = action_horizon 

    @torch.no_grad()
    def sample_action(self,observation : dict):
        if self.action_buffer is None or self.remaining_actions==0:
            sampled_actions = self.model.sample_actions(observation,num_steps=self.num_steps) #(B,Chunk_size,Act_dim)
            sampled_actions = sampled_actions[:,:self.action_horizon,:]
            self.action_buffer = sampled_actions
            self.remaining_actions = self.action_horizon

        return_idx = self.action_horizon-self.remaining_actions
        self.remaining_actions-=1

        return self.action_buffer[:,return_idx,:] #(B,act_dim)