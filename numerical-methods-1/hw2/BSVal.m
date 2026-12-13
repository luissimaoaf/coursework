function V = BSVal(S,K,tau,r,delta,sigma)

    % Computation of d
    d = log(exp(-delta*tau)*S/(exp(-r*tau)*K))/(sigma*sqrt(tau)) ...
        + sigma*sqrt(tau)/2;
    
    % Normal cummulative distribution function computations
    n1 = normcdf(d);
    n2 = normcdf(d-sigma*sqrt(tau));

    % Split the final formula for readability
    v1 = exp(-delta*tau)*S*n1;
    v2 = exp(-r*tau)*K*n2;

    % Final value
    V = v1-v2;
    
end