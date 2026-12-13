
clear
clc
clf

%% Model Parameters

beta = 0.8;
alpha = 0.25;
A = 1.5;
k0 = 0.1;
T = 50;

% number of random plans
% 100+ generates nice results as well
N = 20;

%% Initialization

c=zeros(N+1,T+1);
k=k0*ones(N+1,T+2);
V=zeros(N+1,T+1);

%% Optimal and Random Consumption Plan Generation

for j=0:T

    % optimal plan
    s=0;
    for i=0:T-j
        s=s+(alpha*beta)^i;
    end
    c(1,j+1) = (A*k(1,j+1)^alpha)/s;
    
    % random plans
    if j~=T
        c(2:end,j+1) = rand(N,1).*(0.95*A*k(2:end,j+1).^alpha);
    else
        c(2:end,j+1) = A*k(2:end,j+1).^alpha;
    end

    % updating capital
    k(:,j+2) = A*k(:,j+1).^alpha-c(:,j+1);

    % computing value function
    sumV=0;
    for i=0:j
        sumV = sumV + (beta^(i))*log(c(:,i+1));
    end   
    V(:,j+1) = sumV;
end

hold on

% plotting the optimal curve
f1 = plot(0:50,V(1,:), 'r--');

%plotting the random plans
for j=2:N+1
    plot(0:50,V(j,:))
end

title('Optimal vs Random Consumption Plans')
legend('Optimal','','','','','','','','','','','','','','','','','','','Random','')
xlabel('\tau')
ylabel('Value function')