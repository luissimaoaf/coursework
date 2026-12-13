function sigma = impVol(S,K,tau,r,delta,V)
    
    % Parameters
    sigma0 = rand();  % Initial seed is a random number between 0 and 1
    TOL = 1e-6;       % Tolerance for Newton's method
    MAX_ITER = 100;   % Maximum number of iterations

    % Preparing for the iteration
    n_iter = 0;
    sigma = sigma0;
    f = BSVal(S,K,tau,r,delta,sigma)-V;

    % Newton's method iteration
    while abs(f)>TOL && n_iter<MAX_ITER

        df = partialBSVal(S,K,tau,r,delta,sigma);
        sigma = sigma - f/df;

        f = BSVal(S,K,tau,r,delta,sigma)-V;
        n_iter = n_iter + 1;

    end
    
end