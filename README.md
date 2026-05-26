# Radio ML Research Read Me
Overview of Project
Build a transformer which takes timed radio data cubes with a 4-D tensor(time,x,y,frequency). The model then learns how small changes in the spatial and spectral signatures of emission regions change through time. This will allow the model to resolve missing data of space, frequency, or time and make a representation of behavior in star forming regions.

Objective of project
Design a spatio temporal transformer that learns temporal continuity in radio spectral cubes using the self supervised method. We can then compare to a baseline 3D CNN for fair comparison.

Data
Will query ALMA real radio cubes from the VLA and ALMA will have to ensure that repetitions are removed.
Sampling is very important
Data for the model
Will take 1 cube then will do slight perturbations like small change in brightness or minor pixel shifting or slightly increasing the spectral lines this will add uncertainty but this will be less than instrumental error and cube will still be near identical.we will repeat this multiple times. The structure of the cubes will not change however some underlying things will like mentioned above. With this we can have between 4 and 6 time steps to be the 4th dimension in the tensor.
subsection{Representation
Ensure that we have a uniform frequency grid then we crop to a consistent spatial-spectral size.
Restrict frequency ranges to regions containing strong spectral lines such as CO J=2-1 OR CO J=3-2 as these are useful for self supervised reconstruction
Pre-processing
Ensure data is using consistent unit
Will need to build a binary mask to get rid of invalid voxels
Split data into training, validation and testing
Query data by bands or spectral lines or specific categories 


Transformer
Tokenization
Divide cubes into 4D patches with set time step, spatial patch size, and frequency channels. 
Each patch is flattened and input into a linear projection to generate a token of dimension D
Will need o also spatially and temporally label the patch.
Attention
Will have a global fully joint attention system.  So every token is connected
Architecture
Embedding dimension of 512 with 8 layers of transformer blocks. Will have 6 attention heads per layer. Have 2x feed forward embedding size.
Components
Encoder: process the masked tokens. 
Decoder:predict missing voxels
Self supervised training
Randomly mask 30\% of patch tokens
Model trains on unmasked areas and learns to recreate the masked voxels. 
Must reconstruct OG voxel values of the hidden patches.
Will need L1 loss.
On top of this time-index prediction will be used as an additional target.
Giving the model cubes from certain times and ask for the model to predict

\section{Evaluation metrics=What we are checking works at the end of the project(For Marvellous to read.\emoji{ninja})}
Check if reconstruction preserves spectral line profiles, flux in regions and brightness values. Should learn temporal changes so it shouldn't invent something unrealistic from 1 step to another. Should also classify certain cubes with similarities together.
Visual clustering
\section{Compute plan}
Need access to 1 NVIDIA V100 32GB
With model size of 20-40M parameters
Small patch sizes so a few hundred tokens per cubes
Batch size of 3 cubes
With 5 epoch training 
Frequency bands should be representative for the 20-40000 cubes for the training
1 step will be 4 cubes.
