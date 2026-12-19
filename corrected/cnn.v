// Correctness-first revision. Original implementation retained in Code/.
// Fixed interface contract: one transaction per enabled engine per clock.
// For set mask bits in ascending order, weight[rank % 4] multiplies activation[bit].
// Dense inputs use both groups in parallel. Output wraps modulo 2^18.
// Accept at edge n, result/valid at edge n+7. Async active-high reset.
`timescale 1ns/1ps
module booth_encode8(input wire [7:0] weight, output wire [11:0] encoded);
    function [2:0] recode(input [2:0] bits);
        case (bits)
            3'b000,3'b111: recode=3'b000;
            3'b001,3'b010: recode=3'b001;
            3'b011: recode=3'b010;
            3'b100: recode=3'b110;
            3'b101,3'b110: recode=3'b111;
            default: recode=3'bxxx;
        endcase
    endfunction
    assign encoded={recode(weight[7:5]),recode(weight[5:3]),
                    recode(weight[3:1]),recode({weight[1:0],1'b0})};
endmodule

module booth_mul8(input wire [11:0] encoded, input wire signed [7:0] activation,
                  output wire signed [15:0] product);
    function signed [9:0] partial(input [2:0] digit, input signed [7:0] a);
        reg signed [9:0] x;
        begin
            x={{2{a[7]}},a};
            case (digit)
                3'b000: partial=10'sd0;
                3'b001: partial=x;
                3'b010: partial=x <<< 1;
                3'b110: partial=-(x <<< 1);
                3'b111: partial=-x;
                default: partial=10'sbx;
            endcase
        end
    endfunction
    wire signed [9:0] p0=partial(encoded[2:0],activation);
    wire signed [9:0] p1=partial(encoded[5:3],activation);
    wire signed [9:0] p2=partial(encoded[8:6],activation);
    wire signed [9:0] p3=partial(encoded[11:9],activation);
    wire signed [17:0] x0={{8{p0[9]}},p0}, x1={{8{p1[9]}},p1};
    wire signed [17:0] x2={{8{p2[9]}},p2}, x3={{8{p3[9]}},p3};
    wire signed [17:0] sum=x0+(x1<<<2)+(x2<<<4)+(x3<<<6);
    assign product=sum[15:0];
endmodule

module sparse_cnn_accelerator_top #(
    parameter integer ENGINES=16, BLOCKS=8
) (
    input wire clk, reset_async,
    input wire [ENGINES-1:0] input_valid_bus,
    input wire [40*ENGINES-1:0] weight_mask_buffer,
    input wire [64*BLOCKS-1:0] activation_buffer,
    output wire [18*ENGINES*BLOCKS-1:0] result_buffer,
    output wire [ENGINES*BLOCKS-1:0] valid_buffer
);
    // Four-bit entries: valid bit and activation index. Missing lanes zero.
    function [31:0] compact(input [7:0] mask);
        integer i,k;
        begin
            compact=0; k=0;
            for(i=0;i<8;i=i+1)
                if(mask[i]) begin
                    compact[k*4 +: 4]={1'b1,i[2:0]};
                    k=k+1;
                end
        end
    endfunction
    genvar e,b,k;
    generate for(e=0;e<ENGINES;e=e+1) begin: engine
        reg [7:0] v;
        reg [39:0] wm0;
        reg [47:0] enc1;
        wire [31:0] selections=compact(wm0[7:0]);
        wire [47:0] enc0;
        for(k=0;k<4;k=k+1) begin: weight_encode
            booth_encode8 enc(.weight(wm0[8+8*k+:8]),.encoded(enc0[12*k+:12]));
        end
        always @(posedge clk or posedge reset_async) begin
            if(reset_async) begin v<=0;wm0<=0;enc1<=0;end
            else begin
                v<={v[6:0],input_valid_bus[e]};
                if(input_valid_bus[e]) wm0<=weight_mask_buffer[40*e+:40];
                if(v[0]) enc1<=enc0;
            end
        end
        for(b=0;b<BLOCKS;b=b+1) begin: block
            reg [63:0] acts0;
            reg [63:0] acts1;
            reg signed [15:0] prod2[0:7];
            wire signed [15:0] products[0:7];
            reg signed [18:0] pair3[0:3], half4[0:1];
            reg signed [18:0] total5, total6;
            reg [17:0] result7;
            wire [63:0] selected;
            for(k=0;k<8;k=k+1) begin: lane
                wire [3:0] selection=selections[4*k+:4];
                assign selected[8*k+:8]=selection[3] ? acts0[8*selection[2:0]+:8] : 8'd0;
                booth_mul8 mul(.encoded(enc1[12*(k%4)+:12]),
                    .activation(acts1[8*k+:8]),.product(products[k]));
            end
            integer j;
            always @(posedge clk or posedge reset_async) begin
                if(reset_async) begin
                    acts0<=0;acts1<=0;total5<=0;total6<=0;result7<=0;
                    for(j=0;j<8;j=j+1) prod2[j]<=0;
                    for(j=0;j<4;j=j+1) pair3[j]<=0;
                    for(j=0;j<2;j=j+1) half4[j]<=0;
                end else begin
                    if(input_valid_bus[e]) acts0<=activation_buffer[64*b+:64];
                    if(v[0]) acts1<=selected;
                    if(v[1]) for(j=0;j<8;j=j+1) prod2[j]<=products[j];
                    if(v[2]) for(j=0;j<4;j=j+1)
                        pair3[j]<=$signed(prod2[2*j])+$signed(prod2[2*j+1]);
                    if(v[3]) for(j=0;j<2;j=j+1)
                        half4[j]<=pair3[2*j]+pair3[2*j+1];
                    if(v[4]) total5<=half4[0]+half4[1];
                    if(v[5]) total6<=total5;
                    if(v[6]) result7<=total6[17:0];
                end
            end
            assign result_buffer[18*(e*BLOCKS+b)+:18]=result7;
            assign valid_buffer[e*BLOCKS+b]=v[7];
        end
    end endgenerate
endmodule
