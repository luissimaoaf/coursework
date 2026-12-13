function [sol, iters] = regula_newton(f,df,a,b,seed,tol,max_iter)
    
    % exceptions for invalid inputs
    if ~isa(f,'function_handle') || ~isa(df,'function_handle')
        error('Invalid functions: f and df must be function handles.')
    end

    if b <= a
        error('Invalid interval: we must have a<b.')
    end

    if f(a)*f(b) > 0
        error('Invalid interval: f(a) and f(b) must have opposite signs.')
    end
    
    if seed < a || b<seed
        error('Invalid seed: seed must be inside initial interval.')
    end

    % instancing variables
    c = seed;
    fval = f(c);
    n_iter = 0;
    iters = [c]; %#ok<NBRAK2> 

    % beggining the iteration
    while abs(fval)>tol && n_iter<max_iter
        % we obtain a new "midpoint" c via Newton's method
        c = c - fval/df(c);

        % if c falls outside of our current interval approximation,
        % we instead take the bisection method iteration
        if c<=a || c>=b
            c = (a+b)/2;
        end

        % updating the endpoints
        fval = f(c);
        if fval*f(a) < 0
            b = c;
        else
            a = c;
        end
        
        iters = [iters, c]; %#ok<AGROW> 
        n_iter = n_iter + 1;
    end

    sol = c;
end