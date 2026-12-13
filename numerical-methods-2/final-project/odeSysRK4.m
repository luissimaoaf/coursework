function [t,x] = odeSysRK4(dxdt,tspan,x0,h,varargin)
%%%
%%% odeSysRK4:  first-order system of ODEs solver,
%%%             implementing fourth-order Runge-Kutta method.
%%%   [t,x] = odeSysRK4(dxdt,tspan,x0,h,p1,p2,...)
%%% input:
%%%   dxdt = name of the M-file that evaluates the system of ODEs
%%%   tspan = [ti,tf] where:
%%%            ti is the initial value of the independent variable
%%%            tf is the final value of the independent variable
%%%   x0 = initial value of the dependent variables (given as row vector)
%%%   h = step size
%%%   p1,p2,... = additional parameters used by dxdt
%%% output:
%%%   tp = vector of independent variable (the mesh)
%%%   xp = vector of solution for dependent variables

if nargin<4, error('at least 4 input arguments required'),end
ti=tspan(1);
tf=tspan(2);
if ~(tf>ti),error('upper limit must be greater than lower limit'),end
t=(ti:h:tf)';
n=length(t);
% if necessary, add an additional value of t
% so that the mesh includes tf:
if t(n)<tf
    t(n+1)=tf;
    n=n+1;
end
x=x0'*ones(1,n); % preallocate x to improve efficiency
for i=1:n-1     % implement fourth-order Runge-Kutta method
    k1=dxdt(t(i),x(:,i),varargin{:})';
    xmid=x(:,i)+k1*h/2;
    k2=dxdt(t(i)+h/2,xmid,varargin{:})';
    xmid=x(:,i)+k2*h/2;
    k3=dxdt(t(i)+h/2,xmid,varargin{:})';
    xend=x(:,i)+k3*h;
    k4=dxdt(t(i)+h,xend,varargin{:})';
    phi=(k1+2*(k2+k3)+k4)/6;
    x(:,i+1)=x(:,i)+phi*(t(i+1)-t(i));
end
end