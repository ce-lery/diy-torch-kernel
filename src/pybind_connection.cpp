#include <iostream>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <pybind11/pybind11.h>
#include "linear.h"
#include "optimizer.h"
#include "embedding.h"
#include "fp32_math.h"
#include "activation.h"
#include "nn.h"
#include "sdpa.h"
#include "add.h"
#include "matmul.h"


namespace py = pybind11;


py::object GeluForwardWrapper(py::handle input)
{
    torch::Tensor input_tsr = input.cast<torch::Tensor>();

    torch::Tensor out_tsr = GeluForward(input_tsr);

    return py::cast(std::move(out_tsr));
}

py::object GeluBackwardWrapper(py::handle grad, py::handle input)
{
    torch::Tensor grad_tsr = grad.cast<torch::Tensor>();
    torch::Tensor input_tsr = input.cast<torch::Tensor>();

    torch::Tensor grad_input_tsr = GeluBackward(grad_tsr, input_tsr);

    return py::cast(std::move(grad_input_tsr));
}

py::object LinearForwardWrapper(py::handle input, py::handle weight, py::object bias)
{
    torch::Tensor input_tsr = input.cast<torch::Tensor>();
    torch::Tensor weight_tsr = weight.cast<torch::Tensor>();
    torch::Tensor out_tsr;

    if (bias.is_none()){
        out_tsr = LinearForward(input_tsr, weight_tsr, std::nullopt);
        }
        else{
            torch::Tensor bias_tsr = bias.cast<torch::Tensor>();
        out_tsr = LinearForward(input_tsr, weight_tsr, bias_tsr);
    }
    return py::cast(std::move(out_tsr));
}

std::vector<py::object> LinearBackwardWrapper(py::handle input, py::handle grad_output, py::handle weight, std::array<bool, 3>& output_mask)
{
    torch::Tensor input_tsr = input.cast<torch::Tensor>();
    torch::Tensor grad_output_tsr = grad_output.cast<torch::Tensor>();
    torch::Tensor weight_tsr = weight.cast<torch::Tensor>();

    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> out;
    out = LinearBackward(input_tsr, grad_output_tsr, weight_tsr, output_mask);

    std::vector<py::object> out_vec;
    out_vec.emplace_back(py::cast(std::get<0>(out)));
    out_vec.emplace_back(py::cast(std::get<1>(out)));
    out_vec.emplace_back(py::cast(std::get<2>(out)));
    return out_vec;
}

std::vector<py::object> SgdWrapper(
    py::handle param, 
    py::handle dparam, 
    py::handle state, 
    float lr, 
    float momentum
)
{
    torch::Tensor param_tsr = param.cast<torch::Tensor>();
    torch::Tensor dparam_tsr = dparam.cast<torch::Tensor>();
    torch::Tensor state_tsr = state.cast<torch::Tensor>();
    std::tuple<torch::Tensor, torch::Tensor> ret;

    ret = Sgd(
        param_tsr, 
        dparam_tsr, 
        state_tsr,
        lr,
        momentum
    );

    std::vector<py::object> ret_vec;
    ret_vec.emplace_back(py::cast(std::get<0>(ret)));//param
    ret_vec.emplace_back(py::cast(std::get<1>(ret)));//state
    return ret_vec;
}

std::vector<py::object> AdamwWrapper(
    py::handle param, 
    py::handle dparam, 
    py::handle m, 
    py::handle v, 
    float lr, 
    float beta1,
    float beta2,
    float beta1t,
    float beta2t,
    float eps,
    float weight_decay
)
{
    torch::Tensor param_tsr = param.cast<torch::Tensor>();
    torch::Tensor dparam_tsr = dparam.cast<torch::Tensor>();
    torch::Tensor m_tsr = m.cast<torch::Tensor>();
    torch::Tensor v_tsr = v.cast<torch::Tensor>();
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> ret;

    ret = Adamw(
        param_tsr,
        dparam_tsr,
        m_tsr,
        v_tsr,
        lr,
        beta1,
        beta2,
        beta1t,
        beta2t,
        eps,
        weight_decay
    );

    std::vector<py::object> ret_vec;
    ret_vec.emplace_back(py::cast(std::get<0>(ret)));//param
    ret_vec.emplace_back(py::cast(std::get<1>(ret)));//m
    ret_vec.emplace_back(py::cast(std::get<2>(ret)));//v
    return ret_vec;
}

py::object MseLossForwardWrapper(
    py::handle input, 
    py::handle target
)
{
    torch::Tensor input_tsr = input.cast<torch::Tensor>();
    torch::Tensor target_tsr = target.cast<torch::Tensor>();
    torch::Tensor loss_tsr;

    loss_tsr = MseLossForward(
        input_tsr, 
        target_tsr
    );

    return py::cast(std::move(loss_tsr));
}

std::vector<py::object> MseLossBackwardWrapper(
    py::handle input, 
    py::handle target,
    py::handle grad_output
)
{
    torch::Tensor input_tsr = input.cast<torch::Tensor>();
    torch::Tensor target_tsr = target.cast<torch::Tensor>();
    torch::Tensor grad_output_tsr = grad_output.cast<torch::Tensor>();

    std::tuple<torch::Tensor, torch::Tensor> out;

    out = MseLossBackward(
        input_tsr, 
        target_tsr,
        grad_output_tsr
    );

    std::vector<py::object> out_vec;
    out_vec.emplace_back(py::cast(std::move(std::get<0>(out))));//grad_input
    out_vec.emplace_back(py::cast(std::move(std::get<1>(out))));//grad_target
    return out_vec;
}

py::object EmbeddingForwardWrapper(py::handle weight, py::handle indices)
{
    torch::Tensor weight_tsr = weight.cast<torch::Tensor>();
    torch::Tensor indices_tsr = indices.cast<torch::Tensor>();

    torch::Tensor out_tsr = EmbeddingForward(weight_tsr, indices_tsr);

    return py::cast(std::move(out_tsr));
}

py::object EmbeddingBackwardWrapper(
    py::handle grad, 
    py::handle indices, 
    int64_t num_weights, 
    int64_t padding_idx
)
{
    torch::Tensor grad_tsr = grad.cast<torch::Tensor>();
    torch::Tensor indices_tsr = indices.cast<torch::Tensor>();

    torch::Tensor out_tsr = EmbeddingBackward(
                                grad_tsr, 
                                indices_tsr, 
                                num_weights, 
                                padding_idx
                            );

    return py::cast(std::move(out_tsr));
}

py::object CrossEntropyLossForwardWrapper(
    py::handle input, 
    py::handle target,
    int ignore_index
)
{
    torch::Tensor input_tsr = input.cast<torch::Tensor>();
    torch::Tensor target_tsr = target.cast<torch::Tensor>();
    torch::Tensor loss_tsr;

    loss_tsr = CrossEntropyLossForward(
        input_tsr, 
        target_tsr,
        ignore_index
    );

    return py::cast(std::move(loss_tsr));
}

py::object CrossEntropyLossBackwardWrapper(
    py::handle input, 
    py::handle target,
    int ignore_index
)
{
    torch::Tensor input_tsr = input.cast<torch::Tensor>();
    torch::Tensor target_tsr = target.cast<torch::Tensor>();
    torch::Tensor grad_input_tsr;

    grad_input_tsr = CrossEntropyLossBackward(
        input_tsr, 
        target_tsr,
        ignore_index
    );

    return py::cast(std::move(grad_input_tsr));
}

py::object DropoutForwardWrapper(
    py::handle x, 
    py::handle mask,
    float dropout_ratio,
    bool train,
    uint32_t seed,
    uint64_t offset
)
{
    torch::Tensor x_tsr = x.cast<torch::Tensor>();
    torch::Tensor mask_tsr = mask.cast<torch::Tensor>();
    torch::Tensor out_tsr;

    out_tsr = DropoutForward(
        x_tsr, 
        mask_tsr,
        dropout_ratio,
        train, 
        seed,
        offset
    );

    return py::cast(std::move(out_tsr));
}
py::object DropoutBackwardWrapper(
    py::handle dout, 
    py::handle mask,
    float dropout_ratio
)
{
    torch::Tensor dout_tsr = dout.cast<torch::Tensor>();
    torch::Tensor mask_tsr = mask.cast<torch::Tensor>();
    torch::Tensor din_tsr;

    din_tsr = DropoutBackward(
        dout_tsr, 
        mask_tsr,
        dropout_ratio
    );

    return py::cast(std::move(din_tsr));
}

py::object DytForwardWrapper(
    py::handle x, 
    py::handle alpha,
    py::handle weight, 
    py::handle bias
)
{
    torch::Tensor x_tsr = x.cast<torch::Tensor>();
    torch::Tensor alpha_tsr = alpha.cast<torch::Tensor>();
    torch::Tensor weight_tsr = weight.cast<torch::Tensor>();
    torch::Tensor bias_tsr = bias.cast<torch::Tensor>();
    torch::Tensor out_tsr;

    out_tsr = DytForward(
        x_tsr, 
        alpha_tsr,
        weight_tsr,
        bias_tsr
    );

    return py::cast(std::move(out_tsr));
}

std::vector<py::object> DytBackwardWrapper(
    py::handle x, 
    py::handle alpha,
    py::handle weight, 
    py::handle grad_out
)
{
    torch::Tensor x_tsr = x.cast<torch::Tensor>();
    torch::Tensor alpha_tsr = alpha.cast<torch::Tensor>();
    torch::Tensor weight_tsr = weight.cast<torch::Tensor>();
    torch::Tensor grad_out_tsr = grad_out.cast<torch::Tensor>();

    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> out;

    out = DytBackward(
        x_tsr, 
        alpha_tsr,
        weight_tsr,
        grad_out_tsr
    );

    std::vector<py::object> out_vec;
    out_vec.emplace_back(py::cast(std::move(std::get<0>(out))));//grad_x
    out_vec.emplace_back(py::cast(std::move(std::get<1>(out))));//grad_alpha
    out_vec.emplace_back(py::cast(std::move(std::get<2>(out))));//grad_weight
    out_vec.emplace_back(py::cast(std::move(std::get<3>(out))));//grad_bias
    return out_vec;
}

py::object SumForwardWrapper(py::handle x)
{
    torch::Tensor x_tsr = x.cast<torch::Tensor>();
    torch::Tensor out_tsr;

    out_tsr = SumForward(x_tsr);

    return py::cast(std::move(out_tsr));
}

py::object SumBackwardWrapper(
    py::handle dout,
    py::handle x
)
{
    torch::Tensor dout_tsr = dout.cast<torch::Tensor>();
    torch::Tensor x_tsr = x.cast<torch::Tensor>();
    torch::Tensor dx_tsr;

    dx_tsr = SumBackward(dout_tsr, x_tsr);

    return py::cast(std::move(dx_tsr));
}


std::vector<py::object> SdpaForwardWrapper(
    py::handle q,
    py::handle k, 
    py::handle v,
    py::handle mask
)
{
    torch::Tensor q_tsr = q.cast<torch::Tensor>();
    torch::Tensor k_tsr = k.cast<torch::Tensor>();
    torch::Tensor v_tsr = v.cast<torch::Tensor>();

    std::tuple<torch::Tensor, torch::Tensor> ret;
    if (mask.is_none()){
        ret = SdpaForward(q_tsr,k_tsr,v_tsr,std::nullopt);
    }
    else{
        torch::Tensor mask_tsr = mask.cast<torch::Tensor>();
        ret = SdpaForward(q_tsr,k_tsr,v_tsr,mask_tsr);
    }

    std::vector<py::object> ret_vec;
    ret_vec.emplace_back(py::cast(std::get<0>(ret)));   //out
    ret_vec.emplace_back(py::cast(std::get<1>(ret)));   //w
    return ret_vec;
}


std::vector<py::object> SdpaBackwardWrapper(
    py::handle dout,
    py::handle w,
    py::handle q,
    py::handle k, 
    py::handle v,
    py::handle mask
)
{
    torch::Tensor dout_tsr = dout.cast<torch::Tensor>();
    torch::Tensor w_tsr = w.cast<torch::Tensor>();
    torch::Tensor q_tsr = q.cast<torch::Tensor>();
    torch::Tensor k_tsr = k.cast<torch::Tensor>();
    torch::Tensor v_tsr = v.cast<torch::Tensor>();

    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> ret;
    if (mask.is_none()){
        ret = SdpaBackward(dout_tsr,
                           w_tsr,
                           q_tsr,
                           k_tsr,
                           v_tsr,
                           std::nullopt);
    }
    else{
        torch::Tensor mask_tsr = mask.cast<torch::Tensor>();
        ret = SdpaBackward(dout_tsr,
                           w_tsr,
                           q_tsr,
                           k_tsr,
                           v_tsr,
                           mask_tsr);
    }

    std::vector<py::object> ret_vec;
    ret_vec.emplace_back(py::cast(std::get<0>(ret)));   //dv
    ret_vec.emplace_back(py::cast(std::get<1>(ret)));   //dq
    ret_vec.emplace_back(py::cast(std::get<2>(ret)));   //dk
    return ret_vec;
}

py::object AddWrapper(py::handle x1, py::handle x2)
{
    torch::Tensor x1_tsr = x1.cast<torch::Tensor>();
    torch::Tensor x2_tsr = x2.cast<torch::Tensor>();
    torch::Tensor out_tsr;

    out_tsr = Add(x1_tsr, x2_tsr);

    return py::cast(std::move(out_tsr));
}

py::object SumBatchwiseWrapper(py::handle x)
{
    torch::Tensor x_tsr = x.cast<torch::Tensor>();
    torch::Tensor out_tsr;

    out_tsr = SumBatchwise(x_tsr);

    return py::cast(std::move(out_tsr));
}

py::object SumRowwiseWrapper(py::handle x)
{
    torch::Tensor x_tsr = x.cast<torch::Tensor>();
    torch::Tensor out_tsr;

    out_tsr = SumRowwise(x_tsr);

    return py::cast(std::move(out_tsr));
}

py::object SumColumnwiseWrapper(py::handle x)
{
    torch::Tensor x_tsr = x.cast<torch::Tensor>();
    torch::Tensor out_tsr;

    out_tsr = SumColumnwise(x_tsr);

    return py::cast(std::move(out_tsr));
}

py::object MatmulWrapper(
    py::handle a, 
    py::handle b,
    py::object bias,
    bool broadcastA,
    bool broadcastB,
    bool transposeA,
    bool transposeB
)
{
    torch::Tensor a_tsr = a.cast<torch::Tensor>();
    torch::Tensor b_tsr = b.cast<torch::Tensor>();
    torch::Tensor out_tsr;

    if (bias.is_none()){
        out_tsr = Matmul(
            a_tsr, 
            b_tsr,
            std::nullopt,
            broadcastA,
            broadcastB,
            transposeA,
            transposeB
        );
    }
    else{
        torch::Tensor bias_tsr = bias.cast<torch::Tensor>();
        out_tsr = Matmul(
            a_tsr, 
            b_tsr,
            bias_tsr,
            broadcastA,
            broadcastB,
            transposeA,
            transposeB
        );
    }

    return py::cast(std::move(out_tsr));
}

//https://pybind11.readthedocs.io/en/stable/basics.html
PYBIND11_MODULE(torch_custom_kernel, m)
{
    // py::module m("torch_custom_kernel", "torch cuda custom library");

    m.doc() =  "self-made torch kernel library";
    m.def("gelu_forward", &GeluForwardWrapper, py::arg("input"));
    m.def("gelu_backward", 
        &GeluBackwardWrapper, 
        py::arg("dout"),
        py::arg("input")
    );
    m.def("linear_forward", 
        &LinearForwardWrapper, 
        py::arg("input"),
        py::arg("weight"),
        py::arg("bias")=py::none());
    m.def("linear_backward", 
        &LinearBackwardWrapper, 
        py::arg("input"),
        py::arg("grad_output"),
        py::arg("weight"),
        py::arg("output_mask"));
    m.def("sgd_forward", 
        &SgdWrapper, 
        py::arg("param"),
        py::arg("dparam"),
        py::arg("state"),
        py::arg("lr"),
        py::arg("momentum")
        );
    m.def("adamw_forward",
        &AdamwWrapper,
        py::arg("param"),
        py::arg("dparam"),
        py::arg("m"),
        py::arg("v"),
        py::arg("lr"),
        py::arg("beta1"),
        py::arg("beta2"),
        py::arg("beta1t"),
        py::arg("beta2t"),
        py::arg("eps"),
        py::arg("weight_decay")
    );
    m.def("mse_loss_forward", 
        &MseLossForwardWrapper, 
        py::arg("input"),
        py::arg("target")
    );
    m.def("mse_loss_backward", 
        &MseLossBackwardWrapper, 
        py::arg("input"),
        py::arg("target"),
        py::arg("grad_output")
    );
    m.def("embedding_forward", 
        &EmbeddingForwardWrapper, 
        py::arg("weight"),
        py::arg("indices")
    );
    m.def("embedding_backward", 
        &EmbeddingBackwardWrapper, 
        py::arg("grad"),
        py::arg("indices"),
        py::arg("num_weights"),
        py::arg("padding_idx")
    );
    m.def("cross_entropy_loss_forward", 
        &CrossEntropyLossForwardWrapper, 
        py::arg("input"),
        py::arg("target"),
        py::arg("ignore_index")
    );
    m.def("cross_entropy_loss_backward", 
        &CrossEntropyLossBackwardWrapper, 
        py::arg("input"),
        py::arg("target"),
        py::arg("ignore_index")
    );
    m.def("dropout_forward", 
        &DropoutForwardWrapper, 
        py::arg("x"),
        py::arg("mask"),
        py::arg("drouout_ratio"),
        py::arg("train"),
        py::arg("seed"),
        py::arg("offset")
    );
    m.def("dropout_backward", 
        &DropoutBackwardWrapper, 
        py::arg("dout"),
        py::arg("mask"),
        py::arg("drouout_ratio")
    );
    m.def("dyt_forward", 
        &DytForwardWrapper, 
        py::arg("x"),
        py::arg("alpha"),
        py::arg("weight"),
        py::arg("bias")
    );
    m.def("dyt_backward", 
        &DytBackwardWrapper, 
        py::arg("x"),
        py::arg("alpha"),
        py::arg("weight"),
        py::arg("grad_out")
    );
    m.def("sum_forward", 
        &SumForwardWrapper, 
        py::arg("x")
    );
    m.def("sum_backward", 
        &SumBackwardWrapper, 
        py::arg("dout"),
        py::arg("x")
    );
    m.def("sdpa_forward", 
        &SdpaForwardWrapper, 
        py::arg("q"),
        py::arg("k"),
        py::arg("v"),
        py::arg("mask")
    );
    m.def("sdpa_backward", 
        &SdpaBackwardWrapper, 
        py::arg("dout"),
        py::arg("w"),
        py::arg("q"),
        py::arg("k"),
        py::arg("v"),
        py::arg("mask")
    );
    m.def("add_forward", 
        &AddWrapper, 
        py::arg("x1"),
        py::arg("x2")
    );
    m.def("sum_batchwise", 
        &SumBatchwiseWrapper, 
        py::arg("x")
    );
    m.def("sum_rowwise", 
        &SumRowwiseWrapper, 
        py::arg("x")
    );
    m.def("sum_columnwise", 
        &SumColumnwiseWrapper, 
        py::arg("x")
    );
    m.def("matmul_forward", 
        &MatmulWrapper, 
        py::arg("a"),
        py::arg("b"),
        py::arg("bias"),
        py::arg("broadcastA"),
        py::arg("broadcastB"), 
        py::arg("transposeA"),
        py::arg("transposeB")
    );
    // return m.ptr();

}
