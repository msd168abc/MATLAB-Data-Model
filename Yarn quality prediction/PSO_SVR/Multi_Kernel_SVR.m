%% 数据预处理
clc;clear;close all

% 设置随机数种子
rng(8);
% rng(50),rng(75);条干CV.xlsx;关联度阈值0.65;训练集/测试集划分比例0.8

% 导入数据
orig_data = xlsread('条干CV2.xlsx');

% 标准化
[data, ~] = mapminmax(orig_data');
data = data';

% 绝对值矩阵最大值/最小值
abs_data = abs(data(:, 1:end-1)-data(:, end));
d_max = max(max(abs_data));
d_min = min(min(abs_data));

a = 0.5; % 分辨系数 

% 计算原棉指标关联系数/关联度
laimte = (d_min + a * d_max)./(abs_data + a * d_max);
grey_gamma = mean(laimte);

% 筛选原棉指标序列号
grey_gamma_threshold = 0.65;
[~, idx] = sort(grey_gamma,'descend');
selected_idx = idx(grey_gamma(idx) > grey_gamma_threshold);

% 从orig_data中提取筛选后的列
data1 = orig_data(:, end); 
data1 = [orig_data(:, selected_idx), data1];

% 划分训练集/测试集
features = data1(:, 1:end-1);   
labels = data1(:, end); % 最后一列为标签
num_samples = size(features, 1); 
num_train = round(0.8 * num_samples);

% 随机抽取训练集
idx = randperm(num_samples, num_train);
in_train = features(idx, :);
out_train = labels(idx, :);

% 余下补集作为测试集
idx_test = setdiff(1:num_samples, idx);
in_test = features(idx_test, :);  
out_test = labels(idx_test, :);

% 数据标准化
[input_train, ps1] = mapminmax(in_train');
input_train = input_train';
input_test = mapminmax('apply',in_test', ps1);
input_test = input_test';

[output_train, ps2] = mapminmax(out_train');
output_train = output_train';
output_test = mapminmax('apply', out_test', ps2);
output_test = output_test';

%% 不同核函数SVR模型超参数网格寻优
%% Linear Kernel
C_Range = linspace(10^(-2), 10^(3), 8);
bestC_line = [];
bestRMSE = Inf;

% 网格搜索
for boxConstraint = C_Range
    % 创建SVR模型
    svrmodel_line = fitrsvm(input_train, output_train, 'KernelFunction', 'linear', ...
        'BoxConstraint', boxConstraint);
    
    % 使用交叉验证计算性能指标（均方根误差 RMSE）
    cvMSE = kfoldLoss(crossval(svrmodel_line, 'KFold', 5));
    cvRMSE = sqrt(cvMSE);
    
    % 更新最佳超参数和性能指标
    if cvRMSE < bestRMSE
        bestRMSE = cvRMSE;
        bestC_line = boxConstraint;
    end
end

% 打印最佳超参数
disp(['Linear Best BoxConstraint: ', num2str(bestC_line)]);

% 使用最佳超参数创建最终SVR模型
finalsvrmodel_line = fitrsvm(input_train, output_train, 'KernelFunction', 'linear', ...
    'BoxConstraint', bestC_line);

% 训练集和测试集预测
Predict_line_train = predict(finalsvrmodel_line, input_train);
predict_line_train = mapminmax('reverse',Predict_line_train,ps2);

Predict_line_test = predict(finalsvrmodel_line, input_test);
predict_line_test = mapminmax('reverse',Predict_line_test,ps2);

%% Polynomial Kernel
C_Range = linspace(10^(-2), 10^(3), 8);
Order_Range = 2:1:5;
bestC_poly = [];
bestOrder_poly = [];
bestRMSE = Inf;

% 网格搜索
for boxConstraint = C_Range
    for polynomialOrder = Order_Range
        % 创建SVR模型
        svrmodel_poly = fitrsvm(input_train, output_train, 'KernelFunction', 'polynomial', ...
            'BoxConstraint', boxConstraint, 'PolynomialOrder', polynomialOrder);
        
        % 使用交叉验证计算性能指标（均方根误差 RMSE）
        cvMSE = kfoldLoss(crossval(svrmodel_poly, 'KFold', 5));
        cvRMSE = sqrt(cvMSE);
        
        % 更新最佳超参数和性能指标
        if cvRMSE < bestRMSE
            bestRMSE = cvRMSE;
            bestC_poly = boxConstraint;
            bestOrder_poly = polynomialOrder;
        end
    end
end

% 打印最佳超参数
disp(['Polynomial Best BoxConstraint: ', num2str(bestC_poly)]);
disp(['Polynomial Best PolynomialOrder: ', num2str(bestOrder_poly)]);

% 使用最佳超参数创建最终SVR模型
finalsvrmodel_poly = fitrsvm(input_train, output_train, 'KernelFunction', 'polynomial', ...
    'BoxConstraint', bestC_poly, 'PolynomialOrder', bestOrder_poly);

% 训练集和测试集预测
Predict_poly_train = predict(finalsvrmodel_poly, input_train);
predict_poly_train = mapminmax('reverse',Predict_poly_train,ps2);

Predict_poly_test = predict(finalsvrmodel_poly, input_test);
predict_poly_test = mapminmax('reverse',Predict_poly_test,ps2);

%% Gaussian Kernel
C_Range = linspace(10^(-2), 10^(3), 8);
sigma_Range = linspace(10^(-2), 10^(2), 8);
bestC_gauss = [];
bestsigma_gauss = [];
bestRMSE = Inf;

% 网格搜索
for boxConstraint = C_Range
    for kernelScale = sigma_Range
        % 创建SVR模型
        svrmodel_gaussian = fitrsvm(input_train, output_train, 'KernelFunction', 'gaussian', ...
            'BoxConstraint', boxConstraint, 'KernelScale', kernelScale);
        
        % 使用交叉验证计算性能指标（均方根误差 RMSE）
        cvMSE = kfoldLoss(crossval(svrmodel_gaussian, 'KFold', 5));
        cvRMSE = sqrt(cvMSE);
        
        % 更新最佳超参数和性能指标
        if cvRMSE < bestRMSE
            bestRMSE = cvRMSE;
            bestC_gauss = boxConstraint;
            bestsigma_gauss = kernelScale;
        end
    end
end

% 打印最佳超参数
disp(['Gaussion Best BoxConstraint: ', num2str(bestC_gauss)]);
disp(['Gaussion Best KernelScale: ', num2str(bestsigma_gauss)]);

% 使用最佳超参数创建最终SVR模型
finalsvrmodel_gaussian = fitrsvm(input_train, output_train, 'KernelFunction', 'gaussian', ...
    'BoxConstraint', bestC_gauss, 'KernelScale', bestsigma_gauss);

% 训练集和测试集预测
Predict_gauss_train = predict(finalsvrmodel_gaussian, input_train);
predict_gauss_train = mapminmax('reverse',Predict_gauss_train,ps2);

Predict_gauss_test = predict(finalsvrmodel_gaussian, input_test);
predict_gauss_test = mapminmax('reverse',Predict_gauss_test,ps2);


%% Auto RBF Kernel
C_Range = linspace(10^(-2), 10^(3), 8);
bestC_autoRBF = [];
bestRMSE = Inf;

% 网格搜索
for boxConstraint = C_Range
    % 创建SVR模型
    svrmodel_auto_RBF = fitrsvm(input_train, output_train, 'KernelFunction', 'gaussian', ...
        'BoxConstraint', boxConstraint, 'KernelScale', 'auto');
        
    % 使用交叉验证计算性能指标（均方根误差 RMSE）
    cvMSE = kfoldLoss(crossval(svrmodel_auto_RBF, 'KFold', 5));
    cvRMSE = sqrt(cvMSE);
        
    % 更新最佳超参数和性能指标
    if cvRMSE < bestRMSE
        bestRMSE = cvRMSE;
        bestC_autoRBF = boxConstraint;
    end
end

% 打印最佳超参数
disp(['Auto RBF Best BoxConstraint: ', num2str(bestC_autoRBF)]);

% 使用最佳超参数创建最终SVR模型
finalsvrmodel_autoRBF = fitrsvm(input_train, output_train, 'KernelFunction', 'gaussian', ...
    'BoxConstraint', bestC_autoRBF, 'KernelScale', 'auto');

% 训练集和测试集预测
Predict_autoRBF_train = predict(finalsvrmodel_autoRBF, input_train);
predict_autoRBF_train = mapminmax('reverse',Predict_autoRBF_train,ps2);

Predict_autoRBF_test = predict(finalsvrmodel_autoRBF, input_test);
predict_autoRBF_test = mapminmax('reverse',Predict_autoRBF_test,ps2);

%% 计算误差
% 计算预测误差
line_mse_train = mean((predict_line_train - out_train).^2);
line_rmse_train = sqrt(mean((predict_line_train - out_train).^2));
line_mae_train = mean(abs(predict_line_train - out_train));
line_mre_train = mean(abs((predict_line_train - out_train)./out_train));
line_corr_train = corrcoef(out_train, predict_line_train);
line_r_train = line_corr_train(1, 2);

line_mse_test = mean((predict_line_test - out_test).^2);
line_rmse_test = sqrt(mean((predict_line_test - out_test).^2));
line_mae_test = mean(abs(predict_line_test - out_test));
line_mre_test = mean(abs((predict_line_test - out_test)./out_test));
line_corr_test = corrcoef(out_test, predict_line_test);
line_r_test = line_corr_test(1, 2);

poly_mse_train = mean((predict_poly_train - out_train).^2);
poly_rmse_train = sqrt(mean((predict_poly_train - out_train).^2));
poly_mae_train = mean(abs(predict_poly_train - out_train));
poly_mre_train = mean(abs((predict_poly_train - out_train)./out_train));
poly_corr_train = corrcoef(out_train, predict_poly_train);
poly_r_train = poly_corr_train(1, 2);

poly_mse_test = mean((predict_poly_test - out_test).^2);
poly_rmse_test = sqrt(mean((predict_poly_test - out_test).^2));
poly_mae_test = mean(abs(predict_poly_test - out_test));
poly_mre_test = mean(abs((predict_poly_test - out_test)./out_test));
poly_corr_test = corrcoef(out_test, predict_poly_test);
poly_r_test = poly_corr_test(1, 2);

gauss_mse_train = mean((predict_gauss_train - out_train).^2);
gauss_rmse_train = sqrt(mean((predict_gauss_train - out_train).^2));
gauss_mae_train = mean(abs(predict_gauss_train - out_train));
gauss_mre_train = mean(abs((predict_gauss_train - out_train)./out_train));
gauss_corr_train = corrcoef(out_train, predict_gauss_train);
gauss_r_train = gauss_corr_train(1, 2);

gauss_mse_test = mean((predict_gauss_test - out_test).^2);
gauss_rmse_test = sqrt(mean((predict_gauss_test - out_test).^2));
gauss_mae_test = mean(abs(predict_gauss_test - out_test));
gauss_mre_test = mean(abs((predict_gauss_test - out_test)./out_test));
gauss_corr_test = corrcoef(out_test, predict_gauss_test);
gauss_r_test = gauss_corr_test(1, 2);

autoRBF_mse_train = mean((predict_autoRBF_train - out_train).^2);
autoRBF_rmse_train = sqrt(mean((predict_autoRBF_train - out_train).^2));
autoRBF_mae_train = mean(abs(predict_autoRBF_train - out_train));
autoRBF_mre_train = mean(abs((predict_autoRBF_train - out_train)./out_train));
autoRBF_corr_train = corrcoef(out_train, predict_autoRBF_train);
autoRBF_r_train = autoRBF_corr_train(1, 2);

autoRBF_mse_test = mean((predict_autoRBF_test - out_test).^2);
autoRBF_rmse_test = sqrt(mean((predict_autoRBF_test - out_test).^2));
autoRBF_mae_test = mean(abs(predict_autoRBF_test - out_test));
autoRBF_mre_test = mean(abs((predict_autoRBF_test - out_test)./out_test));
autoRBF_corr_test = corrcoef(out_test, predict_autoRBF_test);
autoRBF_r_test = autoRBF_corr_test(1, 2);

%% 结果可视化
% 训练集预测图像
figure;
subplot(2,1,1);
plot(1:length(out_train), out_train, '-.*', 'LineWidth', 1.2); 
hold on;
plot(1:length(out_train), predict_line_train, '-', 'LineWidth', 1.2);
plot(1:length(out_train), predict_poly_train, '-', 'LineWidth', 1.2);
plot(1:length(out_train), predict_gauss_train, '-', 'LineWidth', 1.2);
plot(1:length(out_train), predict_autoRBF_train, '-', 'LineWidth', 1.2);
grid on;
legend('Actual Values','Linear Kernel','Polynomial Kernel','Gaussian Kernel','AtuoRBF Kernel','FontSize', 8);
xlabel('Sample Numbers');
ylabel('Yarn CV');
box on; % 显示所有边框
set(gca,'box','off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

subplot(2,1,2);
plot(1:length(out_test), out_test, '-.*', 'LineWidth', 1.2); 
hold on;
plot(1:length(out_test), predict_line_test, '-', 'LineWidth', 1.2);
plot(1:length(out_test), predict_poly_test, '-', 'LineWidth', 1.2);
plot(1:length(out_test), predict_gauss_test, '-', 'LineWidth', 1.2);
plot(1:length(out_test), predict_autoRBF_test, '-', 'LineWidth', 1.2);
grid on;
legend('Actual Values','Linear Kernel','Polynomial Kernel','Gaussian Kernel','AtuoRBF Kernel','FontSize', 8);
xlabel('Sample Numbers');
ylabel('Yarn CV');
box on; % 显示所有边框
set(gca,'box','off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

%% 误差数据
% 训练集误差数据
train_errors = [
    line_mse_train, line_rmse_train, line_mae_train, line_mre_train, line_r_train;
    poly_mse_train, poly_rmse_train, poly_mae_train, poly_mre_train, poly_r_train;
    gauss_mse_train, gauss_rmse_train, gauss_mae_train, gauss_mre_train, gauss_r_train;
    autoRBF_mse_train, autoRBF_rmse_train, autoRBF_mae_train, autoRBF_mre_train, autoRBF_r_train;
];

% 测试集误差数据
test_errors = [
    line_mse_test, line_rmse_test, line_mae_test, line_mre_test, line_r_test;
    poly_mse_test, poly_rmse_test, poly_mae_test, poly_mre_test, poly_r_test;
    gauss_mse_test, gauss_rmse_test, gauss_mae_test, gauss_mre_test, gauss_r_test;
    autoRBF_mse_test, autoRBF_rmse_test, autoRBF_mae_test, autoRBF_mre_test, autoRBF_r_test;
];
