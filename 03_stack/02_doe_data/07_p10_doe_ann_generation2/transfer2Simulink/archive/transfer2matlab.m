% Step 1: Define the Legacy Code Tool specification
def = legacy_code('initialize');

% Step 2: Specify the generated C function and header file
def.SFunctionName = 'ann_s_function';  % Name of the generated S-Function
def.OutputFcnSpec = 'void forward(float u1[10], float y1[10])'; % Function signature
def.SourceFiles = {'ann_model.c'};  % Path to your C file
def.HeaderFiles = {};              % If no header file is used, leave empty
def.IncPaths = {};                 % Include paths for additional dependencies (if any)
def.SrcPaths = {};                 % Source paths for additional dependencies

% Step 3: Generate the S-Function
legacy_code('sfcn_cmex_generate', def);
legacy_code('compile', def);

% Step 4: Create a Simulink Block for the S-Function
legacy_code('slblock_generate', def);
