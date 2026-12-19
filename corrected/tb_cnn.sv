`timescale 1ns/1ps
module tb_booth_exhaustive;
 reg signed [7:0] w,a;
 wire [11:0] enc;
 wire signed [15:0] p;
 integer i,j,expected,checks=0;
 booth_encode8 encoder(w,enc);
 booth_mul8 multiplier(enc,a,p);
 initial begin
   for(i=-128;i<=127;i=i+1) for(j=-128;j<=127;j=j+1) begin
     w=i; a=j; expected=i*j; #1;
     if($signed(p)!==expected) $fatal(1,"Booth mismatch w=%0d a=%0d got=%0d expected=%0d",i,j,$signed(p),expected);
     checks=checks+1;
   end
   $display("BOOTH PASS: %0d signed operand pairs",checks); $finish;
 end
endmodule

module tb_cnn;
 reg clk=0,reset_async=0;
 reg [15:0] input_valid_bus=0;
 reg [639:0] weight_mask_buffer=0;
 reg [511:0] activation_buffer=0;
 wire [2303:0] result_buffer;
 wire [127:0] valid_buffer;
 sparse_cnn_accelerator_top dut(.*);
 always #5 clk=~clk;
 reg [127:0] valid_q[0:7];
 reg [2303:0] data_q[0:7];
 integer checks=0, cycles=0, seed=42;
 function [17:0] reference_dot(input [39:0] wm,input [63:0] act);
   integer i,rank,total,w,a;
   begin
      rank=0;total=0;
      for(i=0;i<8;i=i+1) if(wm[i]) begin
        w=$signed(wm[8+8*(rank%4)+:8]); a=$signed(act[8*i+:8]);
        total=total+w*a; rank=rank+1;
      end
      reference_dot=total[17:0];
   end
 endfunction
 task clear;
   integer i;
   begin for(i=0;i<8;i=i+1) begin valid_q[i]=0;data_q[i]=0;end end
 endtask
 task step(input [15:0] valid,input [639:0] wm,input [511:0] acts);
   integer i,e,b,idx;
   begin
      @(negedge clk);input_valid_bus=valid;weight_mask_buffer=wm;activation_buffer=acts;
      @(posedge clk);
      for(i=7;i>0;i=i-1) begin valid_q[i]=valid_q[i-1];data_q[i]=data_q[i-1];end
      for(e=0;e<16;e=e+1) for(b=0;b<8;b=b+1) begin
        idx=e*8+b;
        valid_q[0][idx]=valid[e];
        data_q[0][18*idx+:18]=reference_dot(wm[40*e+:40],acts[64*b+:64]);
      end
      #1;
      if(valid_buffer!==valid_q[7]) $fatal(1,"valid mismatch at cycle %0d got %h expected %h",cycles,valid_buffer,valid_q[7]);
      for(i=0;i<128;i=i+1) if(valid_q[7][i]) begin
         if(result_buffer[18*i+:18]!==data_q[7][18*i+:18])
             $fatal(1,"result mismatch cycle=%0d block=%0d got=%h expected=%h",cycles,i,result_buffer[18*i+:18],data_q[7][18*i+:18]);
         checks=checks+1;
      end
      cycles=cycles+1;
   end
 endtask
 reg [639:0] wm;
 reg [511:0] acts;
 reg [15:0] enables;
 integer i,e,b;
 initial begin
    clear(); #2 reset_async=1; #1;
    if(valid_buffer!==0 || result_buffer!==0) $fatal(1,"reset failed");
    @(negedge clk); reset_async=0;
    // Every mask, including empty, sparse and dense; only engine 0 enabled.
    // Distinct activations ensure that duplicate/zero-fill errors are visible.
    for(i=0;i<256;i=i+1) begin
       wm={16{40'h807f01ff00}};wm[7:0]=i;
       acts={8{64'h807f09fc0302ff11}};
       step(16'h0001,wm,acts);
    end
    // 18-bit overflow policy: eight (-128)*(-128) terms = +131072 wraps.
    step(16'hffff,{16{40'h80808080ff}},{64{8'h80}});
    // Dense/sparse alternation, independent enables, changing weights every cycle.
    for(i=0;i<256;i=i+1) begin
      enables=$random(seed);
      for(e=0;e<16;e=e+1) begin wm[e*40+:32]=$random(seed);wm[e*40+32+:8]=$random(seed);end
      for(b=0;b<16;b=b+1) acts[b*32+:32]=$random(seed);
      step(enables,wm,acts);
    end
    repeat(8) step(0,0,0);
    step(16'hffff,{16{40'h01020304ff}},{64{8'h01}});
    // Flush a transaction still in flight.
    @(negedge clk);reset_async=1;input_valid_bus=0;clear(); #1;
    if(valid_buffer!==0 || result_buffer!==0) $fatal(1,"mid-stream reset failed");
    @(negedge clk);reset_async=0;
    repeat(8) step(0,0,0);
    step(16'h8000,{16{40'h0101010101}},{64{8'h7f}});
    repeat(8) step(0,0,0);
    if(checks<10000) $fatal(1,"insufficient checks: %0d",checks);
    $display("CNN PASS: %0d cycles; %0d valid block results; all 256 masks, reset, random, dense and sparse",cycles,checks);
    $finish;
 end
 initial begin #100000; $fatal(1,"timeout");end
endmodule
