
% Define the system of equations:

ai=1;
af=0.5;
gamma = 0.1;
t0 = 50;

a = @(t) (af+ai*exp(-gamma*(t-t0)))./(1+exp(-gamma*(t-t0)));
dxdtsys=@(t,x,p2,p3,p4) [a(t)*x(1)-p2*x(1)*x(2), -p3*x(2)+p4*x(1)*x(2)];  

h=0.05;
ai=1;
af=0.5;
gamma = 0.1;
t0 = 50;
b=0.3;
c=1.7;
d=0.4;

[t,x]=odeSysRK4(dxdtsys,[0,100],[5.5 2.5],h,b,c,d);  % call ODE solver
%disp([t' x(1,:) x(2,:)])  % display results

clf

% plot x(t) and y(t)
subplot(1,2,1);
plot(t',x(1,:),'b',t',x(2,:),'r');
title('Solution as a function of time');
xlabel('t'); ylabel('x,y');
grid;
hold off
legend({'x(t) numerical','y(t) numerical'},...
    'Position',[0.35 0.77 0.1 0.12]);

%%% plot phase plane y(x)
subplot(1,2,2);
plot(x(1,:),x(2,:),'or');
title('Orbit in phase plane');
xlabel('x'); ylabel('y');
hold off

%%% plot "conserved" quantity
K = a(t)'.*log(x(2,:))-b*x(2,:)+c*log(x(1,:))-d*x(1,:);
figure
plot(t,K)
title('K is not conserved in the non-autonomous system')
ylim([0.4, 0.9])
xlabel('t')
ylabel('K')

