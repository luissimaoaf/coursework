function [M,c] = Jacobi(A,B)
%   Jacobi - Returns the Jacobi matrix M and c vector for the
%            Jacobi iteration method


%%   Test input
if ~ismatrix(A) || size(A,1) ~= size(A,2)
   error('Jacobi: A is not a square matrix.')
end

if ~isequal(size(B), [size(A,2) 1])
    error('Jacobi: Vector B does not have the correct size.');
end

%% Algorithm

D= diag(diag(A));
U= -triu(A,1);
L= -tril(A,-1);

Dinv= inv(D);
M= Dinv*(L+U);
c=Dinv*B;

end