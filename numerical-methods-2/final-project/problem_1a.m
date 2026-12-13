

clear; clc;

%% Parameters and function setting

% Objective function to find a saddle point
objfunc = @(x) x(1)^2 + x(1).^2*x(2) + 2*x(2).^2;

% Stop conditions
Nmax = 50;
errordf = 1e-5;

% Area of interest
a = [0, -3];
b = [3, 0];

% Seeds
Seeds = [1, -2]';

%% Symbolic operations

syms X Y 'real';
v = [X Y]';

S = objfunc(v);
dS = jacobian(S,v);
df = @(x) double(subs(dS,v,x)');

ddS = hessian(S,v);
ddf = @(x) double(subs(ddS,v,x));

%% Initialize Newton's method

Listall=[];
LNit=[];
Lcand=[];
dimSeeds=size(Seeds);
Nseeds=dimSeeds(2);            %% number of seeds

%% Newton's method iteration

for i=1:Nseeds
    
    % First two iterations
    x = Seeds(:,i);        %% choose seed x(3)=0 for Lagrange multiplier
    Listall=[Listall, x];     %% seed (include multiplier) saved in Listall   
    dfx=df(x);                %% gradient at x 
    ddfx=ddf(x);              %% updated hessian 
    p=-ddfx\dfx;              %% search direction
    xNew=x+p;                 %% updated iteration 
    dfxNew=df(xNew);          %% updated gradient
    Listall=[Listall, xNew];  %% updated iteration saved in Listall 
    N=2;                      %% num iterations executed 
    
    % Further iterations
	while norm(dfxNew)>errordf && N<Nmax    %% stopping criteria 
        ddfxNew=ddf(xNew);                  %% updated hessian    
        pNew=-ddfxNew\dfxNew;               %% updated search direction
        xNew=xNew+pNew;                     %% updated iteration 
        Listall=[Listall,xNew];             %% save new x in Listall
        N=N+1;                              %% update numb of iterations
        dfxNew=df(xNew);                    %% updated gradient
   
    end
    LNit=[LNit, N];    %% save no. of iterations used in corresponding list   
    Lcand=[Lcand, xNew]; %% save candidate solution in corresponding list
end

%% Finding the saddle point

saddle = [];

for cand=Lcand
    hess = ddf(cand);
    eigen = eig(hess)
    % testing if the eigenvalues have opposite signs and are not 0
    if prod(eigen)<0 && min(abs(eigen))>1e-3
        saddle = [saddle, cand];
    end
end


%% Results

sizeres = size(saddle);
Nsaddles = sizeres(2);
Nitmean = mean(LNit);

if Nsaddles==0 
    fprintf('No saddle points found.\n');
    return
end

fprintf('Saddle point(s) found:\n')
saddle
fprintf('Average number of iterations: %.1f\n', Nitmean)




%% Plots

close all

levelGraphs(objfunc,a(1),b(1),a(2),b(2));

hold on
set(gca, 'YLim', [a(2),b(2)]);

hold on

graphsLineSearchNvar2(Listall,LNit,Lcand);

hold off
