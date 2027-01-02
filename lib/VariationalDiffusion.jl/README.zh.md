# 隐式变分扩散模型

我们对某个随机前向过程进行采样，得到：

$$
x_t = \alpha_t x_0 + \sigma_t \epsilon
$$

由此可以计算一个变分误差：

$$
R(x_0) = \mathbb{E}_{t, \epsilon}[\omega(t) \| \epsilon_\theta(\alpha_t x_0 + \sigma_t \epsilon, t) - \epsilon \|_2^2]
$$
