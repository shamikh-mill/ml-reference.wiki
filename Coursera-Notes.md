Lesson 1: Introduction to Machine Learning

- The field of study that gives computers the ability to learn without being explicitly programmed. Divided into two major fields:
- Supervised Learning: The method used when the "right" answers are given to the algorithm, and the algorithm is told to find more right answers using these. Examples of the desired outputs are given to the algorithm. 
- Classification: Used for discrete, categorical data. (spam or not spam)
- Regression: Used for numerical, continuous data. (prices)  

- Unsupervised Learning: Used with unlabeled data, the desired outcome is not provided and exploratory techniques are used to find trends. 
- Clustering, segmentation etc. 

## Linear Regression Implementation with Cost Function 
- Cost function lets us figure out the line of best fit.  
- Find the values of the parameters a, b in hypothesis function h(x) = ax + b to make the line of best fit. We choose these parameters using our training set to try and make h(x) as close to the values of y as possible. 
- h(x) tries to predict y, so y - h(x) can be used for some sort of error/cost function. We seek to minimize (hθ(x) - y)^2, and then sum this over the entire training set (to get average, can divide by 2m, m = number of observations). This gives us a cost function J, because of the summation it looks at ALL the data in the training set whenever we compute its value. 

Method for estimating house price from size:  
Training set -> Learning algorithm: size of house (x) -> input into hypothesis (function) -> Estimated price (y)  
h(x) = ax + b  
j(a) = v (cost function when b is constant and a is the only parameter), forms a parabola cost function graph  
We minimize a certain cost functionn which changes according the problem situation. For the model above, we find a value of a that minimizes the value of j(a), v, and this "a" value gives the line of best fit.  
  
j(a, b) = n (cost function when a and b are both parameters), forms a 3D curve graph which we can describe instead as a contour plot.  
This is made up of contour lines, which are the collection of the points a, b that satisfy j(a, b) = c for some fixed constant c. We now find the a, b that get the minimal value on this cost function to find the line of best fit. 

### Parameter Learning: Gradient Descent 
- Used to estimate the parameters that minimize the cost function J(a, b). We have a on the x axis and b on the y axis, and the cost function on the z axis. This forms a 3d-curvature style graph. 
- We succeed when cost function is at the very bottom (min) of this graph. The way we find the min: 
1. Select the gradient of the cost function that reduces J(a, b) the most possible, this is direction of steepest descent. 
2. Make steps down the graph of the cost function in the direction of the steepest descent. 
3. Step size is determined by α, the learning rate parameter. (Large is aggressive gradient descent) 
We can end up at different minima depending on where we start! 

![](http://www.holehouse.org/mlclass/01_02_Introduction_regression_analysis_and_gr_files/Image%20[17].png)  
:= is assignment operator   
- Update θj by setting it to (θj - α) times the partial derivative of the cost function with respect to θj
After each iteration, j, simultaneously update all the parameters for the correct implementation. 
- If already at minimum, derivative term is 0 and we no longer have to update the parameter.  

Understanding Gradient Descent: 
- If the derivative is positive, we are decreasing the value of the parameter, if negative, opposite, and this eventually heads toward the minimum of the function (imagine bottom of parabola graph, in which the parameter is on the x-axis). 
- Learning rate: too small causes slow gradient descent, too large can overstep the minimum and oscillate above and below the minimum. 
- Derivative gets smaller as we approach the minimum, so step size decreases as we approach the minimum, this lets us keep alpha, the learning rate parameter, constant, and still converge to a local minimum. 
- For linear regression, the cost function will have a bow-shaped curvature graph (convex function), which has just one global optima/minima. We initialize our parameters somewhere (usually 0,0), and implement gradient descent until we reach our global minimum, the parameters for this minima give the equation of the line. 
- This is called Batch Gradient Descent- in every step of gradient descent, we use all of the training examples (because of the summation of the error expression across the data). 
- In linear algebra, normal equations can be used to solve for minima of cost functions, but gradient descent scales better with large datasets. 

Matrices and Vector Spaces 
- A 3 x 3 matrix A (uppercase) is an element of the set R^(3 x 3). 
- A vector (lowercase a) is an (N x 1) matrix, number of elements (n) means its a R^n vector. 
- Multiplying matrices: if A is (m * n), B must be (n * x), dimensions will be (m * x). 

- Neat Trick: Computationally efficient way to apply a function to n different values: make a matrix with a column of ones, and then a column of the values, multiply times the two parameters in their own (columnar) matrix. (basically put them in vectors, which assimilate into matrices as columns.) 

- Matrix multiplication can be done by viewing the second matrix on a per vector/per column basis, and multiplying with those. So the i-th column of the matrix C is obtained by taking matrix A and multiplying matrix A with the i-th column of matrix B. From above, if we have A (m * n) and B (m * x), then we do this for i = 1, 2, ... x. 

- Neat Trick: Computationally efficient way to apply multiple functions to multiple different values is by using matrix multiplication. Have a matrix with the input values (1 if scalar), and then a matrix with the parameter values (multiple columns for multiple functions). Shown below: 
![](http://www.holehouse.org/mlclass/03_Linear_algebra_review_files/Image%20[10].png)

Matrix Multiplication Properties 
- Not commutative (order matters). A x B != B x A (may not even be the same dimension) (exception if B is Identity Matrix)
- Is associative, A x (B x C) = (A x B) x C 

- 1 is identity for normal numbers. For matrices, the identity matrix, I, has 1s along the diagonal. Any matrix times this matrix equals the matrix itself. A x I = I x A = A. If A is (m x n), I is (n x n) if A came first. if A came second, I is (n x n). 

Matrix Operations: Inverse and Transpose
- If A is a (m x m) matrix and if it has an inverse, then A x A^(-1) = A^(-1) x A = I. Only square matrices can have inverses. 
- Matrices that don't have an inverse can sometimes be thought of as too close to 0 in some sense (the 0 matrix, which has no inverse). Matrices with no inverse are singular/degenerate matrices. 

Transpose: 
- Mirror the matrix along a 45 degree axis. 
- If A is (m x n) matrix, its transpose is a (n x m) matrix, B. B(ij) = A(ji). 


## Linear Regression with Multiple Features 
<x1,..., xn> is n features, <y> is output. 
So x2 represents a column, the notation for one measure: x1-2 can represent the row-column. In the course videos, the row number is indicated in parentheses, column in subscript. 

New hypothesis form for multivariate linear regression (have multiple variables which try to predict Y): 
h(x) =  θ0 +  θ1x1 +  ...  θnxn 
x0 = 1, an additional zero feature, resulting in (n + 1) dimensional feature vector: 
x = [x0....xn]. x0 = 1 for convenience of notation, allows us to do matrix operations with theta and x, making the θ and xi vectors match element wise 
Parameter vector: 
θ = [ θ0.... θn]. 
h(x) =  θTx ( θ transpose times x). 
![](http://i.imgur.com/0VQJ7Iu.png)

Gradient Descent for Multiple Features 
Purpose: Tuning the parameters of the hypothesis for the least error. 
Hypothesis: h(x) =  θ0x0 +  θ1x1 +  ...  θnxn = θTx
Parameters: θ0, θ1,...θn, think of an (n + 1) dimensional vector
Cost function is a function of the vector:  
![](http://www.holehouse.org/mlclass/04_Linear_Regression_with_multiple_variables_files/Image.png)
Gradient descent:  
![](http://www.holehouse.org/mlclass/04_Linear_Regression_with_multiple_variables_files/Image%20[1].png)

- θj = θj - learning rate (α) times the partial derivative of J(θ) with respect to θJ(...)
- We do this through a simultaneous update of every θj value
Earlier, when n = 1 and we just wanted to figure out two parameters: 
![](http://www.holehouse.org/mlclass/04_Linear_Regression_with_multiple_variables_files/Image%20[2].png)
- What separates this from multivariate? The end has a previously undefined x0(i) as 1, so wasn't shown. So gradient descent for multivariable regression works very similarly.  
 ![](http://www.holehouse.org/mlclass/04_Linear_Regression_with_multiple_variables_files/Image%20[3].png)

What's going on here?  
We're doing this for each j (0 until n) as a simultaneous update (like when n = 1)
So, we re-set θj to θj minus the learning rate (α) times the partial derivative of of the θ vector with respect to θj 
In non-calculus words, this means that we do
- Learning rate times 1/m (makes the maths easier)
- Times the sum of
- The hypothesis taking in the variable vector, minus the actual value of Y, times the j-th value in that variable vector for EACH example.  
It's important to remember that  ![](http://www.holehouse.org/mlclass/04_Linear_Regression_with_multiple_variables_files/Image%20[4].png)


The following techniques allow Gradient Descent to allow much more efficiently:   
We can speed up gradient descent by having each of our input values in roughly the same range. This is because θ will descend quickly on small ranges and slowly on large ranges, and so will oscillate inefficiently down to the optimum when the variables are very uneven.
Feature Scaling  
- Purpose: get every feature into (just approximately) -1 =< xi =< 1 range. Feature x0 is already at 1, in this range. 
- We do this by dividing each value by the max value to have it out of [-1, 1], as written by Ilyas:   
In practice, we want to do a couple of things to our data to make sure gradient descent works as well as it should.
The first thing is called feature scaling. The idea here is to make sure that the various features in the feature vector
are on the same scale, so that one of the features doesn’t dominate the gradient descent. For example, if x1 is your
house’s size, which goes on a scale of 0-2000 square feet, and x2 is your house’s number of bedrooms, which goes on
a scale of 1-5 bedrooms, then the contours will be stretched out in one direction and the descent will take a while
to converge (it will oscillate in one direction, similarly to when α is big).  
The solution to this problem is to divide each feature by its range (or st dev) and subtract a value such that each feature
is approximately in [−1, 1]. It’s okay if this isn’t the exact interval, as long as it’s on the same scale.
Mean Normalization:  
- Replace xi with xi - u (mean), to make features have approximately 0 mean. This does not apply to x0 = 1. Ex: 
If 1000 is the mean and 2000 is the range (max - min), then features in x1 become: x1 = (size−1000)/2000.

Debugging Gradient Descent   
- making sure it works correctly. 
- Choosing the optimal learning rate 

Job of gradient descent is to find the value of theta that hopefully minimizes the cost function. We can check this by graphing the value of the cost function after each iteration of gradient descent, and if working properly, J(0) should be decreasing as the number of iterations increases. Eventually, a flattened curve is reached, indicating reaching convergence. Number of iterations  needed varies. 
If the graph is increasing, change the learning rate! Might be two big and overshooting. For sufficiently small alpha (learning rate), J(0) should decrease on every iteration. But if the learning rate is too small, it can take too many iterations to converge to a minimum, and our algorithm will be very slow. Try running gradient descent over a range of values, [.001, .01, .1, 1], scale these to tune them. 
To summarize:  
If α is too small: slow convergence.  
If α is too large: ￼may not decrease on every iteration and thus may not converge.  

Debugging: A very useful thing to do when your learning process doesn’t seem to be working is to plot the cost
function over the number of iterations. The cost should be going down after every iteration. This curve will also
tell you the number of iterations after which the curve flattens out and you get diminishing returns (note that this
number depends on the application and can vary a great deal). Instead of looking at the graph, one can also come
up with automated convergence tests, e.g. stop when J(θ) decreases by less than a small value, say 10−3
in one iteration. Professor Ng points out that he finds it hard to pick that small value and that looking at the plot is often better.  
More importantly, this curve can highlight problems in your learning method. If J(θ) is increasing, then α is too
big, and the descent is overshooting the minimum. If J is oscillating, it likely means the same. Although it isn’t
proven in the lecture, it is the case that if α is small enough, J(θ) should decrease on every iteration (assuming
differentiable cost function!), but having too small of an α will cause the descent to take too long to converge. In
some cases, an α that is too big will cause slow convergence as well, but that’s uncommon.

Features   
Choice of features and how you can get different learning algorithms by choosing appropriate features
- Polynomial regression for non-linear function
- Example: House price prediction
- Two features: Frontage - width of the plot of land along road (x1), Depth - depth away from road (x2)
- You don't have to use just two features, can create new features
Might decide that an important feature is the land area  
- So, create a new feature = frontage * depth (x3); h(x) = θ0 + θ1x3
- Area is a better indicator
- Often, by defining new features you may get a better 

- Polynomial regression: We can change the behavior or curve of our hypothesis function by making it a quadratic, cubic or square root function (or any other form).
- May fit the data better
- θ0 + θ1x + θ2x2 e.g. here we have a quadratic function
- For housing data could use a quadratic function, but this may not fit the data so well - inflection point means housing prices decrease when size gets really big. We can try using a cubic function instead. 
How do we fit the model to this data.  
To map our old linear hypothesis and cost functions to these polynomial descriptions the easy thing to do is set
x1 = x  
x2 = x^2   
x3 = x^3  
Feature scaling is important here because of the large ranges. 
- Important to know which features to use. 
 
Normal Equation
- For some linear regression problems the normal equation provides a better solution
- So far we've been using gradient descent, iterative algorithm which takes steps to converse
This approach, Normal equation solves for the optimal value of θ analytically. 




