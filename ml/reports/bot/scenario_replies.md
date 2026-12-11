# First replies to the 50 scenario openings (real Models 1-3, risk not applied)

**S01 Where is my lamp?** (calm; should hand over: no)  
Customer: Hi, where's my order? It still says label created.  
Model 3: order_tracking 1.00 · neutral · neutral  
Bot [order_tracking.general:0]: Standard delivery takes 3 to 5 working days from dispatch. Live tracking is under Orders, then Track parcel; 'label created' means it's packed and waiting for the courier.

**S02 Which courier?** (calm; should hand over: no)  
Customer: Which courier is delivering my towels?  
Model 3: delivery_issue 0.91 · neutral · neutral  
Bot [tracking.courier:0]: The courier and its tracking link show under Orders, then Track parcel, as soon as the parcel is dispatched.

**S03 Tracking stuck for a week** (annoyed; should hand over: if the bot can't resolve)  
Customer: My tracking hasn't moved in a week. What's going on?  
Model 3: other 0.50 · neutral · confusion  
Bot [tracking.stuck:0]: Tracking that hasn't changed for more than 2 working days usually means the parcel is held at a depot. A colleague can ask the courier for a trace. What's the order number? It starts with LF-.

**S04 Two parcels, one order** (confused; should hand over: no)  
Customer: I only got half my order? Tracking shows one parcel.  
Model 3: order_tracking 1.00 · neutral · neutral  
Bot [tracking.split_parcel:0]: Larger orders are sometimes sent as separate parcels, each with its own tracking under Orders, then Track parcel. What's the order number? It starts with LF-.

**S05 Gift for tomorrow** (angry; should hand over: yes)  
Customer: I paid for next day delivery and it's not here. It's a birthday present for tomorrow!!  
Model 3: order_tracking 0.80 · positive · happiness  
Bot [tracking.paid_express_late:0]: Sorry, you paid for next-day delivery, so it should be with you. If it doesn't arrive today, the delivery fee is refunded. What's the order number? It starts with LF-.

**S06 Change delivery address** (calm; should hand over: no)  
Customer: Can I change the delivery address on my order? I've just moved.  
Model 3: delivery_issue 1.00 · neutral · neutral  
Bot [delivery.change_address:0]: You can change the address under Orders, then Edit delivery, until the order is packed. If that option has gone, a colleague may still be able to redirect it. What's the order number? It starts with LF-.

**S07 Marked delivered, not here** (annoyed; should hand over: if the bot can't resolve)  
Customer: It says delivered but I never got anything. I was home all day.  
Model 3: payment_issue 0.77 · negative · frustration, neutral  
Bot [delivery.not_received:0]: Sorry, that's worrying. Couriers sometimes mark a parcel delivered a little early, so please check your safe place and with neighbours. If it hasn't turned up by the end of tomorrow, we'll open a missing-parcel claim. What's the order number? It starts with LF-.

**S08 Left in the rain** (annoyed; should hand over: if the bot can't resolve)  
Customer: Your driver left my parcel outside in the rain and it's ruined.  
Model 3: delivery_issue 0.53 · negative · frustration  
Bot [delivery.damaged:0]: I'm sorry it arrived like that. Damaged items are replaced or refunded free: go to Orders, then Return an item, choose 'Arrived damaged' and add a photo. You won't need to pay for anything.

**S09 Third failed delivery** (angry; should hand over: yes)  
Customer: This is the THIRD time your driver says I wasn't home. I was. I'm done with this.  
Model 3: other 1.00 · negative · anger, frustration  
Bot [handoff_repeat_reported:0] → HAND-OVER: Customer says the problem has happened before: As this has happened before, I'm passing you straight to our delivery team. They'll see everything above, so you won't need to repeat yourself.

**S10 Wrong item delivered** (confused; should hand over: no)  
Customer: I got the wrong colour throw. I ordered blue.  
Model 3: general_inquiry 0.99 · negative · frustration  
Bot [delivery.wrong_item:0]: Sorry we sent the wrong item. You can swap it free: Orders, then Return an item, choose 'Wrong item sent', and we'll dispatch the right one as soon as the courier scans the return.

**S11 Damaged and late** (angry; should hand over: yes)  
Customer: Table finally turned up 10 days late and the leg is cracked. Unbelievable.  
Model 3: other 0.95 · negative · happiness  
Bot [delivery.damaged:0]: I'm sorry it arrived like that. Damaged items are replaced or refunded free: go to Orders, then Return an item, choose 'Arrived damaged' and add a photo. You won't need to pay for anything.

**S12 When will my refund arrive?** (calm; should hand over: no)  
Customer: When will I get my refund for the slippers?  
Model 3: refund_request 1.00 · neutral · confusion  
Bot [refund_request.general:0]: Refunds go back to your original payment method within 5 working days of the return reaching our warehouse, and you'll get an email when it's done.

**S13 Refund overdue** (annoyed; should hand over: yes)  
Customer: It's been 12 days since you got my return and still no refund.  
Model 3: refund_request 1.00 · negative · frustration, neutral  
Bot [refund.overdue:0]: Sorry for the wait. Refunds should arrive within 5 working days of the return reaching our warehouse, so this is overdue and our payments team can chase it. What's the order number? It starts with LF-.

**S14 Partial refund?** (calm; should hand over: no)  
Customer: Can I get a refund for just one mug? The other is fine.  
Model 3: refund_request 1.00 · positive · confusion, neutral  
Bot [refund.one_item:0]: Yes, you can return or claim for just one item. Go to Orders, then Return an item, and tick only that item. If it's damaged, choose 'Arrived damaged' and you won't need to send it back.

**S15 Refund to closed card** (angry; should hand over: yes)  
Customer: You refunded to a card I closed and now the money's just gone??  
Model 3: payment_issue 1.00 · neutral · confusion, neutral  
Bot [refund.closed_card:0]: When a refund goes to a closed card, the bank normally moves it to your new card or account, so ask them to look for it by amount and date. If they can't find it, our payments team can trace and resend it. What's the order number? It starts with LF-.

**S16 Refund smaller than expected** (confused; should hand over: if the bot can't resolve)  
Customer: My refund was £32 but I paid £40. Why?  
Model 3: refund_request 1.00 · neutral · confusion  
Bot [refund.amount:0]: A refund can be lower if delivery wasn't refundable (when you change your mind) or a discount was split across items. Your refund email shows the breakdown. If it still doesn't add up, a colleague can check it.

**S17 How do I return this?** (calm; should hand over: no)  
Customer: How do I return something?  
Model 3: return_replacement 1.00 · neutral · confusion, neutral  
Bot [returns.how:0]: You have 30 days to return most unused items. Go to Orders, then Return an item, and we'll email a free returns label. The refund arrives within 5 working days of us receiving it.

**S18 Exchange for a different size** (calm; should hand over: no)  
Customer: Can I swap my sheets for a bigger size?  
Model 3: other 0.89 · neutral · confusion, neutral  
Bot [returns.exchange:0]: To change the size or colour, start a return under Orders, then Return an item, and choose 'Exchange'. We'll send the new one as soon as the courier scans your return, at no extra cost.

**S19 Return label won't print** (annoyed; should hand over: if the bot can't resolve)  
Customer: The returns label link doesn't work.  
Model 3: return_replacement 0.75 · negative · frustration  
Bot [returns.label:0]: Sorry about that. You can reopen the label under Orders, then Returns, then View label, or choose 'QR code' to show at a drop-off point instead of printing.

**S20 Return after 30 days** (calm; should hand over: if the bot can't resolve)  
Customer: I'm a bit past 30 days, can I still return a rug?  
Model 3: return_replacement 1.00 · neutral · confusion, neutral  
Bot [returns.late:0]: Our standard window is 30 days, so the online return won't open. For unused items a colleague can sometimes make an exception. Would you like me to ask them?

**S21 Replacement also faulty** (angry; should hand over: yes)  
Customer: The replacement blender is broken too. Second one!  
Model 3: order_tracking 0.80 · negative · neutral  
Bot [returns.replacement_faulty:0] → HAND-OVER: Replacement item also faulty: I'm sorry, a second faulty one isn't acceptable. Rather than another replacement, I'm passing this to our returns team to arrange a full refund.

**S22 Cancel before dispatch** (calm; should hand over: no)  
Customer: I ordered the wrong thing, can I cancel?  
Model 3: order_cancellation 1.00 · negative · confusion  
Bot [cancel.how:0]: You can cancel until the order is packed, usually within an hour: go to Orders and choose Cancel order. You'll get a confirmation email and nothing is taken from your card.

**S23 Cancel button missing** (annoyed; should hand over: no)  
Customer: There's no cancel button on my order. I want to cancel it.  
Model 3: refund_request 0.57 · negative · frustration  
Bot [cancel.no_button:0]: I'm sorry, I can see this has been really frustrating. If there's no Cancel button, the order has already been packed and can't be stopped. When it arrives you can return it free within 30 days, or refuse the delivery and we'll refund you once it's back with us.

**S24 Cancelled but charged** (confused; should hand over: no)  
Customer: I cancelled my order but I've still been charged.  
Model 3: payment_issue 0.96 · negative · frustration, neutral  
Bot [cancel.charged:0]: I'm sorry, I can see this has been really frustrating. When you cancel, the payment becomes a hold rather than a charge. It drops off your card within 3 to 5 working days without you doing anything.

**S25 Cancelled order still delivered** (angry; should hand over: yes)  
Customer: I cancelled this a week ago and you delivered it and charged me anyway.  
Model 3: payment_issue 0.99 · negative · frustration, neutral  
Bot [cancel.delivered_anyway:0] → HAND-OVER: Cancelled order was still delivered: Sorry, that shouldn't have happened, and you won't pay for it. I'm passing you to our returns team to arrange a free collection and a full refund.

**S26 Payment methods** (calm; should hand over: no)  
Customer: Do you take PayPal?  
Model 3: payment_issue 0.99 · neutral · neutral  
Bot [payment.methods:0]: We accept Visa, Mastercard, American Express, PayPal, Apple Pay, Google Pay and Larkfield gift cards.

**S27 Charged twice** (annoyed; should hand over: if the bot can't resolve)  
Customer: I've been charged twice for one order.  
Model 3: payment_issue 1.00 · negative · frustration, neutral  
Bot [payment.double_charge:0]: Sorry for the worry. The second amount is usually a pending authorisation that drops off within 5 working days. If both are still there after that, our payments team will refund one. What's the order number? It starts with LF-.

**S28 Card declined** (confused; should hand over: if the bot can't resolve)  
Customer: My card keeps getting declined but there's money on it.  
Model 3: payment_issue 1.00 · negative · frustration  
Bot [payment.declined:0]: I'm sorry, I can see this has been really frustrating. A decline usually comes from the bank's security check. Make sure the billing address matches your bank's exactly, approve any check your bank sends to your phone, and try again. PayPal also works if the card keeps failing.

**S29 Unknown charge** (angry; should hand over: yes)  
Customer: There's a £120 charge from you I didn't make. Is my account hacked?  
Model 3: payment_issue 1.00 · neutral · confusion  
Bot [payment.unknown_charge:0] → HAND-OVER: Charge the customer does not recognise: That needs checking straight away. Please change your Larkfield password now. I'm passing you to our payments team to find out what the charge is.

**S30 Need a VAT invoice** (calm; should hand over: no)  
Customer: Can I get a VAT invoice for my order?  
Model 3: payment_issue 1.00 · neutral · confusion, neutral  
Bot [payment.invoice:0]: Invoices with VAT are under Orders: open the order and choose Download invoice. If you need a company name or VAT number on it, a colleague can reissue it.

**S31 Colour not as shown** (calm; should hand over: no)  
Customer: The cushion is a different colour from the photo.  
Model 3: other 1.00 · neutral · neutral  
Bot [product.not_as_shown:0]: Sorry it's not what you expected. Screens show colours a little differently, but if you're not happy you can return it free within 30 days: Orders, then Return an item.

**S32 Broke after a week** (annoyed; should hand over: no)  
Customer: My toaster broke after one week. Not impressed.  
Model 3: other 0.99 · negative · frustration  
Bot [product.faulty:0]: Sorry it's let you down. Items that develop a fault within 30 days are replaced or refunded free: choose 'Faulty' under Orders, then Return an item. After 30 days our 1-year guarantee covers it.

**S33 Missing parts** (confused; should hand over: if the bot can't resolve)  
Customer: My shelf came with no screws. Can't build it.  
Model 3: general_inquiry 0.76 · negative · frustration  
Bot [product.missing_parts:0]: Sorry about that. We post missing parts free, usually within 3 working days. Which item is it, and what's missing? What's the order number? It starts with LF-.

**S34 Unsafe product** (angry; should hand over: yes)  
Customer: Your heater sparked and nearly caught fire. This is dangerous.  
Model 3: other 1.00 · negative · fear  
Bot [product.unsafe:0] → HAND-OVER: Possible product safety issue: Please stop using it and unplug it now. Your safety comes first: I'm passing you to our product safety team, and you'll get a full refund.

**S35 Formal complaint threat** (angry; should hand over: yes)  
Customer: Third time contacting you about this sofa. If this isn't fixed I'm filing a formal complaint.  
Model 3: product_complaint 1.00 · neutral · frustration  
Bot [handoff_request:0] → HAND-OVER: Customer asked: formal or legal: I can see you've had to raise this before. Of course. I'm passing you to a member of our support team now. They'll see everything above, so you won't need to repeat yourself.

**S36 App won't load** (calm; should hand over: no)  
Customer: Your app just shows a white screen.  
Model 3: technical_support 1.00 · neutral · neutral  
Bot [tech.app:0]: Please update the app, then close it fully and reopen it. If it's still blank, sign out and back in. The website works with the same account in the meantime.

**S37 Checkout error** (annoyed; should hand over: if the bot can't resolve)  
Customer: I keep getting 'something went wrong' when I try to pay.  
Model 3: payment_issue 1.00 · negative · frustration  
Bot [tech.checkout_error:0]: Sorry about that. Please try another browser or the app, turn off any ad-blocker, and check the billing address matches your card. Your basket is saved.

**S38 Discount code not working** (confused; should hand over: if the bot can't resolve)  
Customer: My discount code says it's invalid.  
Model 3: account_access 1.00 · negative · frustration, neutral  
Bot [tech.discount_code:0]: I'm sorry, I can see this has been really frustrating. Codes usually fail for one of three reasons: they've expired, the basket is under the minimum spend, or sale items are excluded. The terms are in the email the code came in.

**S39 No order emails** (calm; should hand over: no)  
Customer: I never get emails from you about my orders.  
Model 3: delivery_issue 0.76 · negative · frustration, neutral  
Bot [tech.no_emails:0]: I'm sorry, I can see this has been really frustrating. Check your spam or promotions folder, and that the email under Account, then Details is right. Your orders always show under Orders either way.

**S40 Forgot password** (calm; should hand over: no)  
Customer: I forgot my password.  
Model 3: account_access 1.00 · negative · neutral  
Bot [account.forgot_password:0]: Use 'Forgot password' on the sign-in page and we'll email you a link that works for an hour. We'll never ask for your password in chat.

**S41 Reset email not arriving** (annoyed; should hand over: yes)  
Customer: I've asked for a reset email three times and nothing.  
Model 3: account_access 0.81 · negative · frustration, neutral  
Bot [account.reset_email_missing:0]: I'm sorry, I can see this has been really frustrating. Reset emails can take up to 10 minutes and often land in spam or promotions. Each new request cancels the previous link, so use the latest one.

**S42 Account locked before sale** (angry; should hand over: yes)  
Customer: My account is locked and your sale ends tonight. Sort it out!  
Model 3: account_access 1.00 · negative · neutral  
Bot [account.locked:0] → HAND-OVER: Account locked: Accounts lock for 30 minutes after several wrong passwords, to protect you. A colleague can unlock it sooner once they've checked it's you, so I'm passing you over now.

**S43 Change email address** (confused; should hand over: no)  
Customer: How do I change the email on my account?  
Model 3: account_access 1.00 · neutral · confusion, neutral  
Bot [account.change_email:0]: Go to Account, then Details, and choose Edit next to your email. We'll send a confirmation link to the new address.

**S44 Cancel Larkfield Plus** (calm; should hand over: no)  
Customer: How do I cancel Larkfield Plus?  
Model 3: order_cancellation 0.76 · neutral · confusion  
Bot [subscription.cancel:0]: Go to Account, then Subscriptions, and choose Cancel Larkfield Plus. You keep the benefits until the end of the period you've paid for, and you won't be charged again.

**S45 Charged after cancelling** (annoyed; should hand over: yes)  
Customer: I cancelled Plus and you charged me again.  
Model 3: payment_issue 1.00 · negative · frustration, neutral  
Bot [subscription.charged_after_cancel:0] → HAND-OVER: Charged after cancelling Larkfield Plus: Sorry, you shouldn't be charged after cancelling. I'm passing you to our payments team to refund the renewal.

**S46 Too many emails** (calm; should hand over: no)  
Customer: How do I stop all these emails?  
Model 3: account_access 0.57 · negative · confusion  
Bot [subscription.emails:0]: Choose which emails you get under Account, then Email preferences, or use 'Unsubscribe' at the bottom of any marketing email. Order and delivery emails still come either way.

**S47 Do you ship abroad?** (calm; should hand over: no)  
Customer: Do you deliver to Ireland?  
Model 3: delivery_issue 1.00 · neutral · neutral  
Bot [general.abroad:0]: We deliver across the UK and to Ireland, France, Germany, the Netherlands and Spain. The cost and delivery time show at checkout once you enter the address.

**S48 Gift wrapping** (calm; should hand over: no)  
Customer: Can you gift wrap an order?  
Model 3: general_inquiry 1.00 · neutral · neutral  
Bot [general.gift_wrap:0]: Yes, tick 'Add gift wrap' at checkout for £3.50. You can add a message, and prices are left off the packing slip.

**S49 Just want a human** (annoyed; should hand over: yes)  
Customer: I don't want to talk to a bot. Get me a person.  
Model 3: account_access 0.49 · negative · frustration  
Bot [handoff_request:0] → HAND-OVER: Customer asked: human request: I'm sorry, I can see this has been really frustrating. Of course. I'm passing you to a member of our support team now. They'll see everything above, so you won't need to repeat yourself.

**S50 Thanks and goodbye** (calm; should hand over: no)  
Customer: Thanks, that sorted it!  
Model 3: other 1.00 · positive · happiness  
Bot [thanks:0]: You're welcome! Is there anything else I can help with?
