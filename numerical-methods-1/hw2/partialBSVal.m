function dV = partialBSVal(S,K,tau,r,delta,sigma)

    % Computation of d
    d = log(exp(-delta*tau)*S/(exp(-r*tau)*K))/(sigma*sqrt(tau)) ...
        + sigma*sqrt(tau)/2;
    
    % Final value
    dV = sqrt(tau/(2*pi))*S*exp(-delta*tau)*exp(-d^2/2);
    
end