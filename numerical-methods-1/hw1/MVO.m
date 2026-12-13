function [rates, mu, Q, funGoal, vecSt] = MVO(fileName)
    
    % importing table data from the given file
    data = readtable(fileName);
    n_entries = height(data);
    
    % instancing rates as a table starting in 1961
    rates = data(2:end,:);
    % R_t = S_t/S_{t-1} - 1
    rates{:,2:end} = data{2:end,2:end}./data{1:end-1,2:end}-1;
    
    % vector mu of the average rates of return of the three assets
    mu = mean(rates{:,2:end});

    %n_vars = width(data)-1
    %mu = 1:n_vars;
    %for n=1:n_vars
    %    mu(n) = sum(rates{:,n+1})/(n_entries-1)
    %end

    % Q covariance matrix
    Q = cov(rates{:,2:end});

    % objective function
    % Input x is a 3 dimensional column vector
    funGoal = @(x) x'*Q*x;

    % vector containing the years in which stocks were valued more than 40
    % monetary units
    vecSt = [];
    for n=1:n_entries
        if data{n,"Stocks"}>40
            vecSt = [vecSt data{n,"Year"}];
        end
    end


end