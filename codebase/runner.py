import torch
import torch.optim as optim
import numpy as np
import os

class AnnealRunner():
    """
    A runner for performing annealed Langevin dynamics.

    This class implements annealed Langevin dynamics, a sampling method that uses a
    sequence of decreasing noise levels to guide the sampling process. It is
    particularly useful for drawing samples from complex, high-dimensional
    distributions.
    """
    @staticmethod
    def anneal_langevin_dynamics(score_fn,x0,epss,L_steps_each,vis_callback=None,vis_steps=10,keep_path=False):
        """
        Performs annealed Langevin dynamics sampling.

        This method simulates Langevin dynamics with a series of noise levels (`epss`).
        For each noise level, it runs a fixed number of steps (`L_steps_each`),
        gradually refining the samples. An optional callback can be used for
        visualization.

        Args:
            score_fn (callable): A function that computes the score of the model.
            x0 (torch.Tensor): The initial starting point for the sampling, with a
                shape of `(..., dim)`, where `dim` matches the input dimension of
                the score model.
            epss (list of float): A list of noise levels (variances) to be used
                in sequence.
            L_steps_each (int): The number of Langevin steps to perform for each
                noise level.
            vis_callback (callable, optional): A function to be called for
                visualization purposes. It should accept the current sample, step
                number, and noise level. Defaults to `None`.
            vis_steps (int, optional): The interval at which the `vis_callback`
                is called. Defaults to 10.
            keep_path (bool, optional): If `True`, the entire sampling path is
                returned as a list of tensors. Otherwise, only the final sample
                is returned. Defaults to `False`.

        Returns:
            list of torch.Tensor or torch.Tensor: If `keep_path` is `True`, a list
            containing the initial sample followed by the intermediate states is
            returned. Otherwise, only the final sample is produced.
        """

        x_list=[x0]
        x=x0
        step = 0

        for eps in epss:
            for i in range(L_steps_each):
                step += 1
                x = x + eps/2. * score_fn(x).detach()
                x = x + torch.randn_like(x) * np.sqrt(eps)

                if step % vis_steps ==0  and vis_callback is not None:
                    vis_callback(x,step,eps)

                if keep_path:
                    x_list.append(x)
        
        if keep_path:
            return x_list
        else:
            return x







class BasicRunner():
    """
    A basic runner class for handling model training and sampling.

    This class provides static methods for training a score-based model and
    performing Langevin dynamics for sampling. It is designed to be a simple
    and straightforward way to run experiments.

    Args:
        args (object): A configuration object containing necessary parameters
            such as `device`, `train_epochs`, and `learning_rate`.
    """

    def __init__(self, args):
        """
        Initializes the BasicRunner.

        Args:
            args (object): An object containing command-line arguments or other
                configuration parameters.
        """
        self.args = args
    
    @staticmethod
    def train(args,model,train_loader,sigma=0.1,writter=None,logger=None):
        """
        Performs the training of a score-based model.

        This method implements a standard training loop using the Adam optimizer.
        It computes the loss based on Denoising Score Matching (DSM) and updates
        the model's parameters. Logging and TensorBoard support are also included.

        Args:
            args (object): A configuration object with attributes like `device`,
                `train_epochs`, and `learning_rate`.
            model (nn.Module): The score model to be trained.
            train_loader (DataLoader): The data loader for the training dataset.
            sigma (float, optional): The standard deviation of the noise added to
                the data. Defaults to 0.1.
            writter (SummaryWriter, optional): A TensorBoard writer for logging.
                Defaults to `None`.
            logger (Logger, optional): A logger for recording training progress.
                Defaults to `None`.
        """

        num_epochs = args.train_epochs
        learning_rate = args.learning_rate
       
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)

        model.train()
        for epoch in range(num_epochs):
            all_losses=[]  # initialize the total loss for the epoch
            for batch,[x] in enumerate(train_loader):
                # Zero the parameter gradients
                # optimizer.zero_grad()

                x = x.requires_grad_().to(device=args.device) #[b,2]
                v = torch.randn_like(x, device=args.device)#[b,2]
                v = v * sigma # That's the bug!!
                # DMS loss
                x_ = x + v
                s = model(x_)#[b,dim]
                loss = torch.norm(s + v/(sigma**2), dim=-1)**2 # [b]
                loss = loss.mean()/2. #[1]

                # Backward pass and optimization
                loss.backward()

                #Clip norm
                # grad = nn.utils.clip_grad_norm_(self.model.parameters(), self.clipnorm)

                optimizer.step()
                optimizer.zero_grad()
                all_losses.append(loss.item()) # to scalar

            if logger:
                average_loss = np.mean(all_losses).astype(np.float32)  # calculate the average loss for the epoch
                logger.info(f"Epoch [{epoch+1}/{num_epochs}], Average Loss: {average_loss:.4f}")
            if writter:
                #tb writter
                writter.add_scalar(f'train/loss',loss,epoch)

            # save model
            if (epoch+1) % args.save_epoch == 0:
                model_dir = os.path.join(args.log_dir,"models")
                
                if not os.path.exists(model_dir):
                    os.makedirs(model_dir,exist_ok=True)


                model_path = os.path.join(model_dir,f"model_{epoch}.pth")
                assert not os.path.isfile(model_path),"Model exists" 
                torch.save(model.state_dict(), model_path)
                
                print(f"Trainning done model saved at {epoch}")

                if logger:
                    logger.info(f"Model saved at epoch {epoch+1}.")

    @staticmethod
    def langevin_dynamics(score_fn,x0,L_steps,eps,vis_callback=None,vis_steps=10,keep_path=False):
        """
        Performs basic Langevin dynamics sampling.

        This method generates samples by iteratively applying the Langevin dynamics
        update rule. It uses a fixed noise level (`eps`) and can be used for
        sampling from the distribution learned by the score model.

        Args:
            score_fn (callable): The score function of the model.
            x0 (torch.Tensor): The initial starting point for sampling, with a shape
                matching the model's input dimensions.
            L_steps (int): The total number of Langevin steps to perform.
            eps (float): The noise level (variance) for the sampling process.
            vis_callback (callable, optional): A callback for visualization, which
                takes the current sample and step number as input. Defaults to `None`.
            vis_steps (int, optional): The interval at which the callback is
                invoked. Defaults to 10.
            keep_path (bool, optional): If `True`, returns the full history of
                samples. Otherwise, returns only the final sample. Defaults to `False`.

        Returns:
            list of torch.Tensor or torch.Tensor: The sampling path or the final
            sample, depending on `keep_path`. When the full path is requested the
            first element is ``x0`` and subsequent tensors are moved to the CPU.
        """
        x_list=[x0]
        x=x0
        for i in range(L_steps):
            x = x + eps/2. * score_fn(x).detach()
            x = x + torch.randn_like(x) * np.sqrt(eps)

            if i % vis_steps ==0  and vis_callback is not None:
                vis_callback(x,i)

            if keep_path:
                x_list.append(x.to("cpu"))
        
        if keep_path:
            return x_list
        else:
            return x
        
    @staticmethod
    def not_langevin_dynamics(score_fn,x0,L_steps,eps,vis_callback=None,vis_steps=10,keep_path=False):
        """
        A modified dynamics update without the random noise component.

        This method is an experimental variant of Langevin dynamics that omits the
        random noise injection at each step. This can be useful for studying the
        behavior of the score function in the absence of stochasticity.

        Args:
            score_fn (callable): The score function of the model.
            x0 (torch.Tensor): The initial point for the dynamics.
            L_steps (int): The number of update steps to perform.
            eps (float): The step size for the update.
            vis_callback (callable, optional): A visualization callback. Defaults to `None`.
            vis_steps (int, optional): The frequency of the callback. Defaults to 10.
            keep_path (bool, optional): Whether to return the full trajectory.
                Defaults to `False`.

        Returns:
            list of torch.Tensor or torch.Tensor: The trajectory or final point.
            When ``keep_path`` is ``True`` the initial state is included as the
            first element of the list.
        """
        x_list=[x0]
        x=x0
        for i in range(L_steps):
            x = x + eps/2. * score_fn(x).detach()
            # x = x + torch.randn_like(x) * np.sqrt(eps)

            if i % vis_steps ==0  and vis_callback is not None:
                vis_callback(x,i)

            if keep_path:
                x_list.append(x)
        
        if keep_path:
            return x_list
        else:
            return x


class BasicEnergyRunner():
    """
    A runner for training and sampling from an energy-based model.

    This class provides functionality similar to `BasicRunner` but is specifically
    tailored for energy-based models where the score is derived from an energy
    function.

    Args:
        args (object): A configuration object with necessary parameters.
    """

    def __init__(self, args):
        """
        Initializes the BasicEnergyRunner.

        Args:
            args (object): An object with configuration settings.
        """
        self.args = args
    
    @staticmethod
    def train(args,model,train_loader,sigma=0.1,writter=None,logger=None):
        """
        Trains an energy-based model using Denoising Score Matching.

        This method follows a similar training procedure to the `BasicRunner`'s
        `train` method but assumes the model has a `score` method for computing
        the score from its energy function.

        Args:
            args (object): Configuration object.
            model (nn.Module): The energy-based model to be trained. It should have
                a `score` method that matches the shape of the inputs.
            train_loader (DataLoader): The data loader for training.
            sigma (float, optional): The noise level for DSM. Defaults to 0.1.
            writter (SummaryWriter, optional): TensorBoard writer. Defaults to `None`.
            logger (Logger, optional): Logger for progress updates. Defaults to `None`.
        """

        num_epochs = args.train_epochs
        learning_rate = args.learning_rate
       
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)

        model.train()
        for epoch in range(num_epochs):
            all_losses=[]  # initialize the total loss for the epoch
            for batch,[x] in enumerate(train_loader):
                # Zero the parameter gradients
                # optimizer.zero_grad()

                x = x.requires_grad_().to(device=args.device) #[b,2]
                v = torch.randn_like(x, device=args.device)#[b,2]
                v = v * sigma # That's the bug!!
                # DMS loss
                x_ = x + v
                s = model.score(x_)#[b,dim]
                loss = torch.norm(s + v/(sigma**2), dim=-1)**2 # [b]
                loss = loss.mean()/2. #[1]

                # Backward pass and optimization
                loss.backward()

                #Clip norm
                # grad = nn.utils.clip_grad_norm_(self.model.parameters(), self.clipnorm)

                optimizer.step()
                optimizer.zero_grad()
                all_losses.append(loss.item()) # to scalar

            if logger:
                average_loss = np.mean(all_losses).astype(np.float32)  # calculate the average loss for the epoch
                logger.info(f"Epoch [{epoch+1}/{num_epochs}], Average Loss: {average_loss:.4f}")
            if writter:
                #tb writter
                writter.add_scalar(f'train/loss',loss,epoch)

            # save model
            if (epoch+1) % args.save_epoch == 0:
                model_dir = os.path.join(args.log_dir,"models")
                
                if not os.path.exists(model_dir):
                    os.makedirs(model_dir,exist_ok=True)


                model_path = os.path.join(model_dir,f"model_{epoch}.pth")
                assert not os.path.isfile(model_path),"Model exists" 
                torch.save(model.state_dict(), model_path)
                
                print(f"Trainning done model saved at {epoch}")

                if logger:
                    logger.info(f"Model saved at epoch {epoch+1}.")

    @staticmethod
    def langevin_dynamics(score_fn,x0,L_steps,eps,vis_callback=None,vis_steps=10,keep_path=False):
        """
        Performs Langevin dynamics sampling for the energy-based model.

        This method is identical to the `langevin_dynamics` method in `BasicRunner`
        and is provided for consistency.

        Args:
            score_fn (callable): The score function of the model.
            x0 (torch.Tensor): The initial point for sampling.
            L_steps (int): The number of Langevin steps.
            eps (float): The noise level.
            vis_callback (callable, optional): A visualization callback. Defaults to `None`.
            vis_steps (int, optional): The frequency of the callback. Defaults to 10.
            keep_path (bool, optional): Whether to return the full trajectory.
                Defaults to `False`.

        Returns:
            list of torch.Tensor or torch.Tensor: The sampling path or final sample.
        """
        x_list=[x0]
        x=x0
        for i in range(L_steps):
            x = x + eps/2. * score_fn(x).detach()
            x = x + torch.randn_like(x) * np.sqrt(eps)

            if i % vis_steps ==0  and vis_callback is not None:
                vis_callback(x,i)

            if keep_path:
                x_list.append(x)
        
        if keep_path:
            return x_list
        else:
            return x