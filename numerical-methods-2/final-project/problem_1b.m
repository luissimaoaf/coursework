%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%  EQUALITY-CONSTRAINED OPTIMIZATION  %%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Finding the solution for an equality constraint optimization problem,
% using the Lagrangian formulation and Newton's method

% Clear variables and command window 
clear;clc;

%% Settings

objfunc = @(x) x(1).^2 + x(1).^2*x(2) + 2*x(2).^2;
c=@(x) x(2)-9/14*x(1)^3+1;               %% equality constraint
f=@(x) objfunc(x)-x(3)*(c(x));           %% lagrangian 

% Stop conditions
Nmax = 100;         %% max number of iterations 
errordf = 1e-5;     %% threshold for 1st order condition (max deviation
                    %  permitted for the gradient of the Lagrangian)
% KKT conditions
errorkkt = 1e-5;    %% max deviation permitted for the equality conditions

% Area of interest
a=[-4, -4];
b=[4, 4];

% Seeds
Nseeds = 10;
Lseeds = ones(Nseeds,2).*a+rand(Nseeds,2).*(b-a);
Lseeds = Lseeds';

%% Calculations
 
% Symbolic calculation of Gradient and Hessian
syms X Y Z 'real'; v=[X;Y;Z];   %% 3 unknow variables  
S=f(v);                         %% sym expression for objective function f
dS=jacobian(S,v);               %% sym calculation of gradient 
df=@(x) double(subs(dS,v,x)');  %% numerical gradient defined as handle
ddS=hessian(S,v);               %% sym calculation of hessian 
ddf=@(x) double(subs(ddS,v,x)); %% numerical hessian defined as handle

% Initialize the line search
Listall=[];                     %% of all iterates x_k 
LNit=[];                        %% of number of iterations used
Lopt=[];                        %% optima candidates
dimLseeds=size(Lseeds);
Nseeds=dimLseeds(2);            %% number of seeds 
kktConditions=false(1,Nseeds);  %% initialize KKT conditions
                                 % they are all false to begin with
                             
% Line search using Newton as search direction method (for each seed)
for i=1:Nseeds
    
    % First two iterations
    x=[Lseeds(:,i);0];        %% choose seed x(3)=0 for Lagrange multiplier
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
    
        % Check KKT conditions: because the constraint is an equality, the 
        % complementary condition is verified when the c(x)=0
        if (abs(dfxNew) < errordf) & ...  %% gradient appro. zero
           (abs(c(xNew)) < errorkkt)       %% constraint at x appro. zero
            kktConditions(1,i)=true;       %% save that KKT are verified
            break
        end
    end
    LNit=[LNit, N];    %% save no. of iterations used in corresponding list   
    Lopt=[Lopt, xNew]; %% save candidate solution in corresponding list
end

% No solution found that verifies the KKT conditions
if sum(kktConditions)==0 
    fprintf('No critical points found.\nThe KKT conditions were not met.\n');
    return
end

% Global Minimum
Loptkkt = Lopt(:,kktConditions);  %% solutions satisfying KKT conditions
xopt=Loptkkt(:,1);                %% 1st candidate
for i=2:size(Loptkkt,2)
	if f(xopt)>f(Loptkkt(:,i))    %% if new candidate is better 
        xopt=Loptkkt(:,i);        %% switch   
	end
end

% Outputs
xoptimal=xopt;      %% solution found  
foptimal=f(xopt);	%% value of objective function 
dffinal=df(xopt);	%% gradient at solution
Nitmean=mean(LNit);	%% mean number of iterations used  

%% Results

% Print results    
fprintf('Critical points satisfying the KKT conditions were found.\n');
fprintf('- Optimal solution: (x,y) = (%.2f, %.2f)\n', xoptimal(1:2));
fprintf('- Lagrange multiplier: \x03BB = %.2f\n', xoptimal(3));
fprintf('- Optimal value of objective function: %.2f\n', foptimal);
fprintf('- Mean number of iterations used: %.1f\n', Nitmean);


%% Plots

close all

% Lists to plot constraint
Lx=[a(1):0.1:b(1)];       %%% x values of constraint
Ly=9/14*Lx.^3-1;          %%% y values of constraint

levelGraphs(objfunc,a(1),b(1),a(2),b(2))    %%% draws level sets  
                                            %%% seperate M-file
hold on
set(gca, 'YLim', [a(2),b(2)]);
plot(Lx,Ly,'c--','LineWidth',3)

hold on

Listall2=Listall(1:2,:);
Lopt2=Lopt(1:2,:);
graphsLineSearchNvar2(Listall2,LNit,Lopt2)   %%% graph treatment of iteration
                                        %%% seperate M-file                                        

hold off